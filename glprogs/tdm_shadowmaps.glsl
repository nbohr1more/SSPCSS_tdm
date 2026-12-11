/*****************************************************************************
The Dark Mod GPL Source Code

This file is part of the The Dark Mod Source Code, originally based
on the Doom 3 GPL Source Code as published in 2011.

The Dark Mod Source Code is free software: you can redistribute it
and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation, either version 3 of the License,
or (at your option) any later version. For details, see LICENSE.TXT.

Project: The Dark Mod (http://www.thedarkmod.com/)

******************************************************************************/

#pragma tdm_include "tdm_utils.glsl"
#pragma tdm_include "tdm_poissondisk.glsl"  // note: adds uniform

// 0 = legacy: the same Poisson pattern for every pixel, uniform weights
// 1 = the pattern is rotated by a per-pixel angle (bands become fine noise) and samples are weighted by a tent (smoother penumbra edge)
uniform float u_softShadowsFilter;

// Physical light radius matching wedge penumbra scale (r_softShadowsRadius = 1.0 gives max(0.06, 0.01 * blockerZ))
float effectiveLightRadius(float softRadius, float blockerZ) {
	return max(softRadius, 0.0) * max(0.06, 0.01 * blockerZ);
}

// angle (as seen from the light) of the penumbra of a blocker at blockerZ from the light, gap = distance from the blocker to the receiver
float softShadowBlurAngle(float softRadius, float gap, float blockerZ, float lightDist) {
	float bZ = max(blockerZ, max(0.06, 0.005 * lightDist));
	float radius = effectiveLightRadius(softRadius, bZ);
	return (radius / bZ) * gap / max(lightDist, 1e-4);
}

// r_shadowMapCullFront: the map holds back faces, a pixel is shadowed by a back face up to this share of the normal error margin BEHIND it.
#define SHADOWMAP_CULLFRONT_MARGIN_WORLD 0.5
#define SHADOWMAP_CULLFRONT_MARGIN_ENTITY -0.0995
float g_shadowMapCullFrontMargin = SHADOWMAP_CULLFRONT_MARGIN_WORLD;	// set by the caller

// r_shadowMapDebug 6: (litFar, litNear, layerSeparation)
vec3 g_penumbraDebug = vec3(1.0, 1.0, 0.0);

mat2 softShadowsPatternRotation() {
	if (u_softShadowsFilter < 0.5)
		return mat2(1.0, 0.0, 0.0, 1.0);
	vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
	float a = 6.2831853 * fract(magic.z * fract(dot(gl_FragCoord.xy, magic.xy)));
	float c = cos(a), s = sin(a);
	return mat2(c, s, -s, c);
}

float softShadowsSampleWeight(vec2 s) {
	return u_softShadowsFilter < 0.5 ? 1.0 : 1.0 - 0.6 * dot(s, s);
}

vec3 CubeMapDirectionToUv(vec3 v, out int faceIdx) {
	vec3 v1 = abs(v);
	float maxV = max(v1.x, max(v1.y, v1.z));
	faceIdx = 0;
	if(maxV == v.x) {
		v1 = -v.zyx;
	}
	else if(maxV == -v.x) {
		v1 = v.zyx * vec3(1, -1, 1);
		faceIdx = 1;
	}
	else if(maxV == v.y) {
		v1 = v.xzy * vec3(1, 1, -1);
		faceIdx = 2;
	}
	else if(maxV == -v.y) {
		v1 = v.xzy * vec3(1, -1, 1);
		faceIdx = 3;
	}
	else if(maxV == v.z) {
		v1 = v.xyz * vec3(1, -1, -1);
		faceIdx = 4;
	}
	else { //if(maxV == -v.z) {
		v1 = v.xyz * vec3(-1, -1, 1);
		faceIdx = 5;
	}
	v1.xy /= -v1.z;
	return v1;
}

//shadowRect defines where one face of this light is within the map atlas:
//  (offsetX, offsetY, ?, size)     (all from 0..1)
//lightVec is world-space vector from the light origin to the fragment being considered
//returns positive distance along face normal of cube map (i.e. along coordinate where lightVec has maximum absolute value)
float ShadowAtlasForVector(in sampler2D shadowMapTexture, vec4 shadowRect, vec3 lightVec) {
	int faceIdx;
	vec3 v1 = CubeMapDirectionToUv(lightVec, faceIdx);
	vec2 texSize = textureSize(shadowMapTexture, 0);
	vec2 shadow2d = (v1.xy * .5 + vec2(.5) ) * shadowRect.ww + shadowRect.xy;
	shadow2d.x += (shadowRect.w + 1./texSize.x) * faceIdx;
	float d = textureLod(shadowMapTexture, shadow2d, 0).r;
	return 1 / (1 - d);
}
#if TDM_allow_ARB_texture_gather
vec4 ShadowAtlasForVector4(in sampler2D shadowMapTexture, vec4 shadowRect, vec3 lightVec, out vec4 sampleWeights) {
	int faceIdx;
	vec3 v1 = CubeMapDirectionToUv(lightVec, faceIdx);
	vec2 texSize = textureSize(shadowMapTexture, 0);
	vec2 shadow2d = (v1.xy * .5 + vec2(.5) ) * shadowRect.ww + shadowRect.xy;
	shadow2d.x += (shadowRect.w + 1./texSize.x) * faceIdx;
#if GL_ARB_texture_gather
	vec4 d = textureGather(shadowMapTexture, shadow2d);
#else
	vec4 d = textureLod(shadowMapTexture, shadow2d, 0).rrrr;
#endif
	vec2 wgt = fract(shadow2d * texSize - 0.5);
	vec2 mwgt = vec2(1) - wgt;
	sampleWeights = vec4(mwgt.x, wgt.x, wgt.x, mwgt.x) * vec4(wgt.y, wgt.y, mwgt.y, mwgt.y);
	return vec4(1) / (vec4(1) - d);
}
#endif

// shadow map tap of the soft shadow filter: returns -1 if the tap is lit, otherwise the penumbra size (as angle) of the blocker which hides it
float softShadowTapBlocker(
	sampler2D shadowMap, vec4 shadowRect, vec3 L, vec3 orthoAxisX, vec3 orthoAxisY, vec2 sp, float radius,
	vec3 worldNormal, float lightFallAngle, float centerFragZ, float secFallAngle, float errorMargin,
	float softRadius, float lightDist, float searchAngle, bool isEntity
) {
	vec3 perturbedLightDir = normalize(L + radius * (sp.x * orthoAxisX + sp.y * orthoAxisY));
	float dotDpL = max(max(abs(perturbedLightDir.x), abs(perturbedLightDir.y)), abs(perturbedLightDir.z));
	float slopeRatio = isEntity ? 1.0 : clamp(max(lightFallAngle, 0.05) / max(-dot(worldNormal, perturbedLightDir), 0.05), 0.5, 2.0);
	float distCoeff = slopeRatio * (dotDpL * secFallAngle);
	float fragZ = centerFragZ * distCoeff;
	float blockerZ = ShadowAtlasForVector(shadowMap, shadowRect, perturbedLightDir);
	if (blockerZ >= fragZ - errorMargin)
		return -1.0;
	float blockerDist = blockerZ / max(dotDpL, 1e-4);
	float gap = min(max(fragZ - blockerZ, 0.0) / max(dotDpL, 1e-4), max(lightDist - blockerDist, 0.0));
	return clamp(softShadowBlurAngle(softRadius, gap, blockerDist, lightDist), 1e-6, searchAngle);
}

// Light-space PCSS (used for entities / parallax-offset receivers / translucent surfaces / alpha shadows):
// uses the unified wedge light radius law (r_softShadowsRadius * max(0.06, 0.01 * blockerZ)),
// r_softShadowsQuality sample count, and exact min(litNear, litFar) penumbra blending.
float computeShadowMapCoefficient(
	vec3 worldFromLight, vec3 worldNormal,
	sampler2D shadowMap, vec4 shadowRect,
	int softQuality, float softRadius, bool shadowMapCullFrontHack
) {
	float shadowMapResolution = (textureSize(shadowMap, 0).x * shadowRect.w);

	vec3 L = normalize(worldFromLight);
	vec3 absL = abs(worldFromLight);
	float maxAbsL = max(absL.x, max(absL.y, absL.z));
	float lightFallAngle = -dot(worldNormal, L);

#ifdef SHADOWMAP_NO_FALL_ANGLE_LIMITER
	float fallAngleLimiter = 1.0;
#else
	float fallAngleLimiter = smoothstep(0.01, 0.05, lightFallAngle);
#endif
	float rawMargin = 5.0 * maxAbsL / ( shadowMapResolution * max(lightFallAngle, 0.1) );
	float errorMargin = shadowMapCullFrontHack ? (rawMargin * -g_shadowMapCullFrontMargin) : rawMargin;
	bool isEntity = shadowMapCullFrontHack && g_shadowMapCullFrontMargin < 0.0;

	float centerFragZ = maxAbsL;
#if STGATILOV_USEGATHER && defined(GL_ARB_texture_gather)
	vec4 wgt;
	vec4 centerBlockerZ4 = ShadowAtlasForVector4(shadowMap, shadowRect, L, wgt);
	float lit = dot(wgt, step(centerFragZ - errorMargin, centerBlockerZ4));
	float centerBlockerZ = min(min(centerBlockerZ4.x, centerBlockerZ4.y), min(centerBlockerZ4.z, centerBlockerZ4.w));
#else
	float centerBlockerZ = ShadowAtlasForVector(shadowMap, shadowRect, L);
	float lit = float(centerBlockerZ >= centerFragZ - errorMargin);
#endif
	if (softQuality <= 0)
		return lit * fallAngleLimiter;

	float lightDist = max(length(worldFromLight), 1e-4);
	float secFallAngle = lightDist / maxAbsL;

	vec3 nonCollinear = vec3(1, 0, 0);
	if (absL.x == maxAbsL)
		nonCollinear = vec3(0, 1, 0);
	vec3 orthoAxisX = normalize(cross(L, nonCollinear));
	vec3 orthoAxisY = cross(L, orthoAxisX);

	float searchAngle = clamp(max(0.025 * max(softRadius, 0.0), 0.35 * max(softRadius, 0.0) / max(lightDist, 10.0)), 0.015, 0.12);
	float minBlurRel = 1.0 / max(secFallAngle * shadowMapResolution, 1.0);
	// Positive margin for genuine foreground blocker distance (must be >= rawMargin so receiver wall steps never self-trigger dNear)
	float blockerMargin = rawMargin;

	mat2 patternRot = softShadowsPatternRotation();
	float minAngle = searchAngle;
	float maxAngle = 0.0;
	float centerAngle = 0.0;
	int blockerCnt = 0;

	if (centerBlockerZ < centerFragZ - blockerMargin) {
		float blockerDist = centerBlockerZ * secFallAngle;
		float gap = max(lightDist - blockerDist, 0.0);
		float b = clamp(softShadowBlurAngle(softRadius, gap, blockerDist, lightDist), minBlurRel, searchAngle);
		minAngle = min(minAngle, b);
		maxAngle = max(maxAngle, b);
		centerAngle = b;
		blockerCnt++;
	}

	int searchTaps = clamp(softQuality / 2, 4, softQuality);
	for (int i = 0; i < searchTaps; i++) {
		vec2 s = softShadowsDiskSample(i);
		vec2 sp = (patternRot * s) * length(s);
		vec3 perturbedLightDir = normalize(L + searchAngle * (sp.x * orthoAxisX + sp.y * orthoAxisY));
		float blockerZ = ShadowAtlasForVector(shadowMap, shadowRect, perturbedLightDir);
		float dotDpL = max(max(abs(perturbedLightDir.x), abs(perturbedLightDir.y)), abs(perturbedLightDir.z));
		float slopeRatio = isEntity ? 1.0 : clamp(max(lightFallAngle, 0.05) / max(-dot(worldNormal, perturbedLightDir), 0.05), 0.65, 1.35);
		float distCoeff = slopeRatio * (dotDpL * secFallAngle);
		float fragZ = centerFragZ * distCoeff;
		if (blockerZ < fragZ - blockerMargin) {
			float blockerDist = blockerZ / max(dotDpL, 1e-4);
			float gap = min((fragZ - blockerZ) / max(dotDpL, 1e-4), max(lightDist - blockerDist, 0.0));
			float b = clamp(softShadowBlurAngle(softRadius, gap, blockerDist, lightDist), minBlurRel, searchAngle);
			minAngle = min(minAngle, b);
			maxAngle = max(maxAngle, b);
			blockerCnt++;
		}
	}

	if (blockerCnt == 0)
		return lit * fallAngleLimiter;

	float blurNear = max(minAngle, minBlurRel);
	float blurFar = max(maxAngle, blurNear);
	float splitBlur = sqrt(blurNear * blurFar);
	float isMultiLayer = smoothstep(1.60, 2.40, blurFar / max(blurNear, 1e-6));

	float occNear = 0.0;
	float occFar = 0.0;
	float wSum = 0.25;
	if (centerBlockerZ < centerFragZ - errorMargin) {
		float farShareC = mix(1.0, smoothstep(0.55 * splitBlur, 0.90 * splitBlur, centerAngle), isMultiLayer);
		occNear += 0.25;
		occFar  += 0.25 * farShareC;
	}

	float tapBias = errorMargin * (errorMargin > 0.0 ? 1.5 : 1.0 / 1.5);
	for (int i = 0; i < softQuality; i++) {
		vec2 s = softShadowsDiskSample(i);
		vec2 sp = patternRot * s;
		float sampleWeight = softShadowsSampleWeight(s);
		wSum += sampleWeight;

		float bN = softShadowTapBlocker(
			shadowMap, shadowRect, L, orthoAxisX, orthoAxisY, sp, blurNear,
			worldNormal, lightFallAngle, centerFragZ, secFallAngle, tapBias, softRadius, lightDist, searchAngle, isEntity
		);
		if (bN >= 0.0) {
			occNear += sampleWeight;
		}

		float bF = (isMultiLayer > 0.01) ? softShadowTapBlocker(
			shadowMap, shadowRect, L, orthoAxisX, orthoAxisY, sp, blurFar,
			worldNormal, lightFallAngle, centerFragZ, secFallAngle, tapBias, softRadius, lightDist, searchAngle, isEntity
		) : bN;
		if (bF >= 0.0) {
			float farShare = mix(1.0, smoothstep(0.55 * splitBlur, 0.90 * splitBlur, bF), isMultiLayer);
			occFar += sampleWeight * farShare;
		}
	}

	float litNear = clamp(1.0 - occNear / max(wSum, 1e-4), 0.0, 1.0);
	float litFar = clamp(1.0 - occFar / max(wSum, 1e-4), 0.0, 1.0);
	g_penumbraDebug = vec3(litFar, litNear, isMultiLayer);

	// Use min on single-layer blockers, and bound separated near penumbras by far penumbra brightness on multi-layer overlaps
	return mix(min(litNear, litFar), litNear * litFar, isMultiLayer) * fallAngleLimiter;
}

// Mask pass of the SSPCSS pipeline for shadow maps (Pass 1):
// Returns vec4(hardNear, hardFar, dNear, dFar):
//   R = hardNear (0..1 hard shadow including all casters)
//   G = hardFar  (0..1 hard shadow with isolated near-only casters attenuated so they do not cast giant far-penumbra halos)
//   B = dNear    (nearest blocker-to-receiver distance in world units, -1 if none)
//   A = dFar     (farthest blocker-to-receiver distance in world units, -1 if none)
vec4 computeShadowMapHardAndDualGap(
	vec3 worldFromLight, vec3 worldNormal,
	sampler2D shadowMap, vec4 shadowRect,
	int softQuality, float softRadius, bool shadowMapCullFrontHack
) {
	float shadowMapResolution = (textureSize(shadowMap, 0).x * shadowRect.w);

	vec3 L = normalize(worldFromLight);
	vec3 absL = abs(worldFromLight);
	float maxAbsL = max(absL.x, max(absL.y, absL.z));
	float lightFallAngle = -dot(worldNormal, L);
	float rawMargin = 5.0 * maxAbsL / ( shadowMapResolution * max(lightFallAngle, 0.1) );
	float errorMargin = shadowMapCullFrontHack ? (rawMargin * -g_shadowMapCullFrontMargin) : rawMargin;

	float centerFragZ = maxAbsL;
#if STGATILOV_USEGATHER && defined(GL_ARB_texture_gather)
	vec4 wgt;
	vec4 centerBlockerZ4 = ShadowAtlasForVector4(shadowMap, shadowRect, L, wgt);
	float lit = dot(wgt, step(centerFragZ - errorMargin, centerBlockerZ4));
	float centerBlockerZ = min(min(centerBlockerZ4.x, centerBlockerZ4.y), min(centerBlockerZ4.z, centerBlockerZ4.w));
#else
	float centerBlockerZ = ShadowAtlasForVector(shadowMap, shadowRect, L);
	float lit = float(centerBlockerZ >= centerFragZ - errorMargin);
#endif
	float lightDist = max(length(worldFromLight), 1e-4);
	float secFallAngle = lightDist / maxAbsL;
	// Positive margin >= rawMargin prevents grazing receiver texel steps from self-triggering tiny dNear
	float blockerMargin = rawMargin;

	float dNear = 1e9;
	float dFar = -1.0;
	float centerGap = -1.0;
	if (centerBlockerZ < centerFragZ - blockerMargin) {
		centerGap = clamp(lightDist - centerBlockerZ * secFallAngle, 0.0, lightDist);
		dNear = min(dNear, centerGap);
		dFar = max(dFar, centerGap);
	}

	if (softQuality > 0) {
		vec3 nonCollinear = vec3(1, 0, 0);
		if (absL.x == maxAbsL)
			nonCollinear = vec3(0, 1, 0);
		vec3 orthoAxisX = normalize(cross(L, nonCollinear));
		vec3 orthoAxisY = cross(L, orthoAxisX);

		float searchAngle = clamp(max(0.025 * max(softRadius, 0.0), 0.35 * max(softRadius, 0.0) / max(lightDist, 10.0)), 0.015, 0.12);
		mat2 patternRot = softShadowsPatternRotation();

		for (int i = 0; i < softQuality; i++) {
			vec2 s = softShadowsDiskSample(i);
			vec2 sp = (patternRot * s) * length(s);
			vec3 perturbedLightDir = normalize(L + searchAngle * (sp.x * orthoAxisX + sp.y * orthoAxisY));
			float blockerZ = ShadowAtlasForVector(shadowMap, shadowRect, perturbedLightDir);
			float dotDpL = max(max(abs(perturbedLightDir.x), abs(perturbedLightDir.y)), abs(perturbedLightDir.z));
			float distCoeff = clamp(max(lightFallAngle, 0.05) / max(-dot(worldNormal, perturbedLightDir), 0.05), 0.65, 1.35) * (dotDpL * secFallAngle);
			float fragZ = centerFragZ * distCoeff;
			if (blockerZ < fragZ - blockerMargin) {
				float blockerDist = blockerZ / max(dotDpL, 1e-4);
				float tapGap = min((fragZ - blockerZ) / max(dotDpL, 1e-4), max(lightDist - blockerDist, 0.0));
				dNear = min(dNear, tapGap);
				dFar = max(dFar, tapGap);
			}
		}
	}

	if (dFar < 0.0)
		dNear = -1.0;

	float hardBase = clamp(lit, 0.0, 1.0);
	float hardNear = hardBase;
	float hardFar = hardBase;
	if (dNear >= 0.0 && dFar > 0.0) {
		float effCenterGap = (centerGap >= 0.0) ? centerGap : (hardBase < 0.999 ? 0.0 : -1.0);
		if (effCenterGap >= 0.0) {
			float bNear   = softShadowBlurAngle(softRadius, dNear,        max(lightDist - dNear,        0.0), lightDist);
			float bFar    = softShadowBlurAngle(softRadius, dFar,         max(lightDist - dFar,         0.0), lightDist);
			float bCenter = softShadowBlurAngle(softRadius, effCenterGap, max(lightDist - effCenterGap, 0.0), lightDist);
			float minBlur = softShadowBlurAngle(softRadius, 0.5,          max(lightDist - 0.5,          0.0), lightDist);
			float multiLayer = smoothstep(1.60, 2.40, bFar / max(bNear, max(minBlur, 1e-6)));
			float splitB = sqrt(max(bNear, max(minBlur, 1e-6)) * max(bFar, max(minBlur, 1e-6)));
			float farWeight = smoothstep(0.55 * splitB, 0.90 * splitB, bCenter);
			hardFar = mix(hardBase, 1.0, multiLayer * (1.0 - farWeight));
			if (centerGap >= 0.0) {
				float nearLift = smoothstep(0.75 * splitB, 1.05 * splitB, bCenter);
				hardNear = mix(hardBase, 1.0, multiLayer * nearLift);
			}
		}
	}
	return vec4(hardNear, hardFar, dNear, dFar);
}

// Debug helper: describes the decision of the central shadow map sample (no soft shadows).
// x: 0 = shadowed, 1 = lit, 2 = lit because the shadow map texel is empty (nothing was rendered there), 3 = lit, but within the error margin band (ambiguous)
// y: absolute value of error margin, in shadow map texels
vec2 debugShadowMapCenter(
	vec3 worldFromLight, vec3 worldNormal,
	sampler2D shadowMap, vec4 shadowRect, bool shadowMapCullFrontHack
) {
	float shadowMapResolution = (textureSize(shadowMap, 0).x * shadowRect.w);
	vec3 L = normalize(worldFromLight);
	vec3 absL = abs(worldFromLight);
	float maxAbsL = max(absL.x, max(absL.y, absL.z));
	float lightFallAngle = -dot(worldNormal, L);
	float errorMargin = 5.0 * maxAbsL / ( shadowMapResolution * max(lightFallAngle, 0.1) );
	if (shadowMapCullFrontHack)
		errorMargin *= -g_shadowMapCullFrontMargin;
	float fragZ = maxAbsL;
	float blockerZ = ShadowAtlasForVector(shadowMap, shadowRect, L);
	float marginTexels = abs(errorMargin) * shadowMapResolution / maxAbsL;
	float state;
	if (blockerZ < fragZ - errorMargin)
		state = 0.0;
	else if (blockerZ > 1e6)
		state = 2.0;
	else if (abs(blockerZ - (fragZ - errorMargin)) < 0.5 * abs(errorMargin))
		state = 3.0;
	else
		state = 1.0;
	return vec2(state, marginTexels);
}