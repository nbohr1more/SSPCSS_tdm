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
#version 330 core

// Shared Separable Anisotropic Bilateral SSPCSS Blur Shader
// Works identically over both Stencil (SSPCSS_STENCIL = 1) and Shadow Map (SSPCSS_STENCIL = 0) paths:
//   SSPCSS_PASS = 0: Horizontal Separable Bilateral Gaussian Blur + anisotropic screen-space sigma projection
//                    Outputs RGBA16F: (horizNear, horizFar, sigmaNearY, sigmaFarY)
//   SSPCSS_PASS = 1: Vertical Separable Bilateral Gaussian Blur + exact min(litNear, litFar) overlap combination
//                    Outputs RG16F: (min(litNear, litFar), dFar)

#pragma tdm_define "SSPCSS_PASS"
#pragma tdm_define "SSPCSS_STENCIL"

#ifndef SSPCSS_PASS
#define SSPCSS_PASS 0
#endif
#ifndef SSPCSS_STENCIL
#define SSPCSS_STENCIL 0
#endif

#pragma tdm_include "tdm_utils.glsl"
#pragma tdm_include "tdm_shadowstencilsoft_shared.glsl"

in vec2 var_TexCoord;
out vec4 FragColor;

uniform sampler2D u_depthTexture;
uniform mat4 u_projectionMatrix;
uniform vec3 u_lightPosView;
uniform int u_softQuality;
uniform vec4 u_region;	// inclusive pixel bounds (x1, y1, x2, y2)
uniform float u_stencilSoftMaxBlur;

#if SSPCSS_PASS == 0

uniform float u_softRadius;

#if SSPCSS_STENCIL

uniform usampler2D u_stencilTexture;
uniform sampler2D u_silhouetteTexture;
uniform int u_useSilhouette;
uniform sampler2D u_stencilMipmapsTexture;
uniform ivec2 u_stencilMipmapsLevel;
uniform vec4 u_stencilMipmapsScissor;

float sspcssIGN(vec2 pixelPos) {
	vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
	return fract(magic.z * fract(dot(pixelPos, magic.xy)));
}

vec2 sspcssContactBlockerDist(
	sampler2D depthTex, mat4 proj,
	vec3 P_v, vec3 N_v, vec3 L_dir, float rawLightDist,
	float lightRadius, float maxSearchDist, float noise, int steps,
	vec2 uvMin, vec2 uvMax
) {
	vec3 up = abs(L_dir.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
	vec3 w1 = normalize(cross(L_dir, up));
	vec3 w2 = cross(L_dir, w1);

	float minBlockerDist = 1e9;
	float maxBlockerDist = 0.0;
	float coneTan = clamp(lightRadius / max(rawLightDist, 8.0), 0.04, 0.25) * 0.4;

	float invP00 = 1.0 / proj[0][0];
	float invP11 = 1.0 / proj[1][1];
	float p20 = proj[2][0];
	float p21 = proj[2][1];
	float p22 = proj[2][2];
	float p32 = proj[3][2];

	for (int i = 0; i < steps; i++) {
		float frac = (float(i) + noise) / float(steps);
		float t = maxSearchDist * frac * sqrt(frac);
		float angle = 2.3999632 * float(i) + noise * 6.2831853;
		float spread = t * coneTan * (0.25 + 0.75 * frac);
		vec3 Q_v = P_v + t * L_dir + spread * (cos(angle) * w1 + sin(angle) * w2);

		vec4 clip = proj * vec4(Q_v, 1.0);
		if (clip.w <= 0.0)
			continue;
		vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
		if (any(lessThan(uv, uvMin)) || any(greaterThan(uv, uvMax)))
			continue;

		float sceneDepth = textureLod(depthTex, uv, 0.0).r;
		float zEye = p32 / min(p22 + (2.0 * sceneDepth - 1.0), -1e-5);
		vec2 ndc = uv * 2.0 - 1.0;
		vec3 B_v = vec3((ndc.x + p20) * zEye * invP00, (ndc.y + p21) * zEye * invP11, -zEye);

		float dz = (-Q_v.z) - zEye;
		float bias = 0.006 * (-P_v.z) + 0.02 * t;
		vec3 diff = B_v - P_v;
		float dist3D = length(diff);

		if (dz > bias && dist3D < maxSearchDist) {
			float along = dot(L_dir, diff);
			if (dot(N_v, diff) > 0.08 * dist3D && along > 0.15 * dist3D) {
				minBlockerDist = min(minBlockerDist, along);
				maxBlockerDist = max(maxBlockerDist, along);
			}
		}
	}

	return minBlockerDist < 1e8 ? vec2(minBlockerDist, maxBlockerDist) : vec2(-1.0);
}

float sspcssPenumbraWorldWidth(float gap, float rawLightDist, float softRad, float minBZ) {
	float bZ = max(rawLightDist - gap, minBZ);
	float r = softRad * max(0.06, 0.01 * bZ);
	return r * gap / bZ;
}

bool isStencilOverlapEdge(
	ivec2 pixX, float zX, float zBand, vec2 seedHalf,
	ivec2 regMin, ivec2 regMax, float p22, float p32
) {
	ivec2 seedPix = clamp(ivec2(seedHalf) * 2 + ivec2(1), regMin, regMax);
	vec2 delta = vec2(seedPix - pixX);
	float dist = length(delta);
	if (dist >= 2.0) {
		vec2 dir = delta / dist;
		for (int s = 1; s <= 2; ++s) {
			ivec2 probe = clamp(ivec2(round(vec2(seedPix) + (2.0 * float(s)) * dir)), regMin, regMax);
			float dP = texelFetch(u_depthTexture, probe, 0).r;
			if (dP >= 1.0)
				continue;
			float zP = p32 / min(p22 + (2.0 * dP - 1.0), -1e-5);
			if (abs(zP - zX) > zBand)
				continue;
			uint stP = texelFetch(u_stencilTexture, probe, 0).r;
			if (stP <= 128u)
				return false;
			if (stP >= 130u)
				return true;
		}
		return false;
	}
	bool sawOverlap = false;
	bool sawLit = false;
	for (int k = 0; k < 4; ++k) {
		ivec2 off = ivec2((k == 0) ? 2 : (k == 1 ? -2 : 0), (k == 2) ? 2 : (k == 3 ? -2 : 0));
		ivec2 probe = clamp(pixX + off, regMin, regMax);
		float dP = texelFetch(u_depthTexture, probe, 0).r;
		if (dP >= 1.0)
			continue;
		float zP = p32 / min(p22 + (2.0 * dP - 1.0), -1e-5);
		if (abs(zP - zX) > zBand)
			continue;
		uint stP = texelFetch(u_stencilTexture, probe, 0).r;
		if (stP <= 128u)
			sawLit = true;
		if (stP >= 130u)
			sawOverlap = true;
	}
	return sawOverlap && !sawLit;
}

void evalStencilNearFar(
	uint stVal, float wNearQ, float wFarQ, float splitW, float multiLayer, bool isOverlapEdge,
	out float hNear, out float hFar
) {
	if (stVal <= 128u) {
		hNear = 1.0;
		hFar = 1.0;
		return;
	}
	if (stVal >= 130u || multiLayer <= 0.001) {
		hNear = 0.0;
		hFar = 0.0;
		return;
	}
	float farEdgeN = (wNearQ >= 0.0) ? smoothstep(0.75 * splitW, 1.05 * splitW, wNearQ) : 1.0;
	float farEdgeF = (wFarQ  >= 0.0) ? smoothstep(0.55 * splitW, 0.90 * splitW, wFarQ)  : 1.0;
	float nearMask = isOverlapEdge ? (1.0 - farEdgeN) : farEdgeN;
	float farMask  = isOverlapEdge ? farEdgeN         : (1.0 - farEdgeF);
	hNear = mix(0.0, 1.0, multiLayer * nearMask);
	hFar  = mix(0.0, 1.0, multiLayer * farMask);
}

#else

uniform sampler2D u_maskTexture;

#endif

void main() {
	vec2 texSize = vec2(textureSize(u_depthTexture, 0));
	vec2 pixSize = vec2(1.0) / texSize;
	vec2 uv = gl_FragCoord.xy * pixSize;
	ivec2 pix = ivec2(gl_FragCoord.xy);

	float invP00 = 1.0 / u_projectionMatrix[0][0];
	float invP11 = 1.0 / u_projectionMatrix[1][1];
	float p20 = u_projectionMatrix[2][0];
	float p21 = u_projectionMatrix[2][1];
	float p22 = u_projectionMatrix[2][2];
	float p32 = u_projectionMatrix[3][2];

	float depth = texelFetch(u_depthTexture, pix, 0).r;
	float zC = p32 / min(p22 + (2.0 * min(depth, 0.999999) - 1.0), -1e-5);
	vec2 ndc = uv * 2.0 - 1.0;
	float xSlope = (ndc.x + p20) * invP00;
	float ySlope = (ndc.y + p21) * invP11;
	vec3 P_v = vec3(xSlope * zC, ySlope * zC, -zC);

	// Uniform control flow normal reconstruction before any early return
	vec3 N_v = cross(dFdx(P_v), dFdy(P_v));
	if (depth >= 1.0) {
		FragColor = vec4(1.0, 1.0, 0.0, 0.0);
		return;
	}
	float nLen = length(N_v);
	N_v = nLen > 1e-8 ? N_v / nLen : normalize(-P_v);
	if (dot(N_v, -P_v) < 0.0)
		N_v = -N_v;

	ivec2 regMin = max(ivec2(u_region.xy), ivec2(0));
	ivec2 regMax = min(ivec2(u_region.zw), ivec2(texSize) - ivec2(1));

#if SSPCSS_STENCIL
	if (u_stencilMipmapsLevel.x >= 0) {
		regMin = max(regMin, ivec2(u_stencilMipmapsScissor.xy));
		regMax = min(regMax, ivec2(u_stencilMipmapsScissor.zw));

		float tileSize = float(1 << u_stencilMipmapsLevel.x);
		vec2 tileMinCenter = (floor(u_stencilMipmapsScissor.xy / tileSize) + 0.5) * tileSize;
		vec2 tileMaxCenter = (floor(u_stencilMipmapsScissor.zw / tileSize) + 0.5) * tileSize;
		vec2 pixelCoords = clamp(gl_FragCoord.xy, tileMinCenter, tileMaxCenter);
		vec2 mipmapsFullSize = textureSize(u_stencilMipmapsTexture, 0) * (1 << u_stencilMipmapsLevel.y);
		float mipmapValue = textureLod(
			u_stencilMipmapsTexture,
			pixelCoords / mipmapsFullSize,
			u_stencilMipmapsLevel.x - u_stencilMipmapsLevel.y
		).r;
		if (mipmapValue == 0.0) {
			FragColor = vec4(0.0, 0.0, 0.0, 0.0);
			return;
		} else if (mipmapValue == 1.0) {
			FragColor = vec4(1.0, 1.0, 0.0, 0.0);
			return;
		}
	}
#endif

	vec3 toLight = u_lightPosView - P_v;
	float rawLightDist = max(length(toLight), 1e-3);
	vec3 L_dir = toLight / rawLightDist;

	float hardNearC;
	float hardFarC;
	float dNear;
	float dFar;

	float maxKernelPx = computeMaxBlurAxisLength(texSize.y, float(u_softQuality), u_stencilSoftMaxBlur);

#if SSPCSS_STENCIL
	uint stC = texelFetch(u_stencilTexture, pix, 0).r;
	float gapNearC = -1.0;
	float gapFarC = -1.0;
	vec2 seedHalfC = vec2(-1.0);
	float zBand = 0.02 * zC + 0.5;
	dNear = -1.0;
	dFar = -1.0;
	ivec2 silMax = ivec2(0);
	if (u_useSilhouette != 0) {
		silMax = textureSize(u_silhouetteTexture, 0) - ivec2(1);
		vec2 silPos = vec2(pix) * 0.5 - 0.5;
		ivec2 silBase = ivec2(floor(silPos));
		vec2 silFrac = clamp(silPos - vec2(silBase), 0.0, 1.0);
		ivec2 silPix = clamp(pix / 2, ivec2(0), silMax);
		vec4 silCenter = texelFetch(u_silhouetteTexture, silPix, 0);
		if (silCenter.r < 2.5e4) {
			gapNearC = max(rawLightDist - silCenter.g, 0.05);
			gapFarC  = max(rawLightDist - silCenter.r, 0.05);
			seedHalfC = silCenter.ba;
		}

		// 2x2 bilinear depth-gated silhouette interpolation eliminates half-res Voronoi block cliffs
		float tapN[4];
		float tapF[4];
		float tapW[4];
		float maxF = -1.0;
		float wSumN = 0.0;
		float sumN = 0.0;
		for (int k = 0; k < 4; ++k) {
			tapN[k] = 0.0;
			tapF[k] = 0.0;
			tapW[k] = 0.0;
			ivec2 off = ivec2(k & 1, (k >> 1) & 1);
			ivec2 sp = clamp(silBase + off, ivec2(0), silMax);
			vec4 sk = texelFetch(u_silhouetteTexture, sp, 0);
			if (sk.r >= 2.5e4)
				continue;
			ivec2 dp = clamp(sp * 2 + ivec2(1), regMin, regMax);
			float dTap = texelFetch(u_depthTexture, dp, 0).r;
			if (dTap >= 1.0)
				continue;
			float zTap = p32 / min(p22 + (2.0 * dTap - 1.0), -1e-5);
			if (abs(zTap - zC) > zBand)
				continue;
			float gF = rawLightDist - sk.r;
			if (gF <= 0.05)
				continue;
			float gN = max(rawLightDist - sk.g, 0.05);
			gF = max(gF, gN);
			float wx = (off.x == 0) ? (1.0 - silFrac.x) : silFrac.x;
			float wy = (off.y == 0) ? (1.0 - silFrac.y) : silFrac.y;
			float w = max(wx * wy, 1e-3);
			tapN[k] = gN;
			tapF[k] = gF;
			tapW[k] = w;
			maxF = max(maxF, gF);
			sumN += gN * w;
			wSumN += w;
		}
		if (maxF > 0.0 && wSumN > 0.0) {
			float sumF = 0.0;
			float wSumF = 0.0;
			float farCut = 0.70 * maxF;
			for (int k = 0; k < 4; ++k) {
				if (tapW[k] > 0.0 && tapF[k] >= farCut) {
					sumF += tapF[k] * tapW[k];
					wSumF += tapW[k];
				}
			}
			dFar = wSumF > 0.0 ? (sumF / wSumF) : maxF;
			float avgN = sumN / wSumN;
			dNear = (stC <= 128u || gapNearC < 0.0) ? avgN : min(gapNearC * 1.25, avgN);

			// Connected shadow probe recovers occluded far-blocker gap without crossing lit floor into unrelated shadows
			float probeMax = clamp(maxKernelPx, 12.0, 42.0);
			for (int d = 0; d < 8; ++d) {
				float ang = 0.78539816 * float(d);
				vec2 rayDir = vec2(cos(ang), sin(ang));
				int numSteps = (stC >= 129u) ? 3 : 2;
				for (int s = 1; s <= numSteps; ++s) {
					float distPx = (stC >= 129u)
						? (probeMax * (float(s) / 3.0))
						: ((s == 1) ? min(probeMax * 0.35, 12.0) : (probeMax * 0.75));
					ivec2 qp = clamp(pix + ivec2(round(rayDir * distPx)), regMin, regMax);
					float dQ = texelFetch(u_depthTexture, qp, 0).r;
					if (dQ >= 1.0)
						break;
					float zQ = p32 / min(p22 + (2.0 * dQ - 1.0), -1e-5);
					if (abs(zQ - zC) > zBand)
						break;
					uint stQ = texelFetch(u_stencilTexture, qp, 0).r;
					if (stQ <= 128u)
						break;
					vec2 silQ = texelFetch(u_silhouetteTexture, clamp(qp / 2, ivec2(0), silMax), 0).rg;
					if (silQ.r < 2.5e4) {
						vec2 ndcQ = (vec2(qp) + 0.5) * pixSize * 2.0 - 1.0;
						vec3 Q_v = vec3((ndcQ.x + p20) * zQ * invP00, (ndcQ.y + p21) * zQ * invP11, -zQ);
						float gFQ = length(u_lightPosView - Q_v) - silQ.r;
						if (gFQ > dFar)
							dFar = gFQ;
					}
				}
			}
		}
	}
	bool hasSilhouetteSeparation = (u_useSilhouette != 0 && dNear >= 0.0 && dFar > 0.0);
	if (dNear < 0.0) {
		float ign2 = sspcssIGN(gl_FragCoord.xy + vec2(5.588238, 5.588238));
		float maxSearchDist = min(52.0, rawLightDist * 0.75);
		int blockerSteps = clamp(u_softQuality / 2, 4, 12);
		vec2 uvMin = (vec2(regMin) + 0.5) * pixSize;
		vec2 uvMax = (vec2(regMax) + 0.5) * pixSize;
		float searchRadius = max(u_softRadius, 0.1) * max(0.06, 0.005 * rawLightDist);
		vec2 occ = sspcssContactBlockerDist(
			u_depthTexture, u_projectionMatrix,
			P_v, N_v, L_dir, rawLightDist,
			searchRadius, maxSearchDist, ign2, blockerSteps,
			uvMin, uvMax
		);
		dNear = occ.x;
		dFar = occ.y;
		if (gapNearC < 0.0) {
			gapNearC = occ.x;
			gapFarC = occ.y;
		}
	}
#else
	vec4 maskC = texelFetch(u_maskTexture, pix, 0);
	if (maskC.r > 0.999 && maskC.a < 0.0) {
		FragColor = vec4(1.0, 1.0, 0.0, 0.0);
		return;
	}
	hardNearC = maskC.r;
	hardFarC = maskC.g;
	dNear = maskC.b;
	dFar = maskC.a;
#endif

	// Pure PCSS penumbra width matching wedge physical scale: R(bZ) = u_softRadius * max(0.06, 0.01 * bZ), w = R(bZ) * gap / bZ
	float softRad = max(u_softRadius, 0.0);
	float minBZ = max(0.06, 0.005 * rawLightDist);
	float pixelWorldSize = abs(zC) * 2.0 * invP11 / texSize.y;
	float minWorldBlur = 3.1 * (texSize.y / 1080.0) * pixelWorldSize;

	float wNear, wFar;
	if (dNear >= 0.0) {
		float dFarEff = max(dFar, dNear);
		wNear = sspcssPenumbraWorldWidth(dNear, rawLightDist, softRad, minBZ);
		wFar  = sspcssPenumbraWorldWidth(dFarEff, rawLightDist, softRad, minBZ);
	} else {
#if SSPCSS_STENCIL
		float dFb = 0.75 * min(clamp(0.25 * rawLightDist, 52.0, 140.0), rawLightDist * 0.75);
		wNear = wFar = sspcssPenumbraWorldWidth(dFb, rawLightDist, softRad, minBZ);
#else
		wNear = wFar = 0.0;
#endif
	}

	wNear = sqrt(wNear * wNear + minWorldBlur * minWorldBlur);
	wFar  = sqrt(wFar  * wFar  + minWorldBlur * minWorldBlur);

	// Gaussian standard deviation matching circular disk 10%-90% penumbra transition width
	float sigmaNearW = 0.608 * wNear;
	float sigmaFarW  = 0.608 * wFar;

	// Anisotropic surface tangent basis with normal foreshortening and light-grazing elongation
	vec3 perpL = L_dir - dot(L_dir, N_v) * N_v;
	vec3 alongDirW = dot(perpL, perpL) > 1e-6
		? normalize(perpL)
		: normalize(cross(N_v, abs(N_v.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
	vec3 orthoDirW = cross(N_v, alongDirW);
	float NdotL = dot(L_dir, N_v);
	vec3 unitAlong = alongDirW / max(NdotL, 0.25);
	vec3 unitOrtho = orthoDirW;

	float invW = 1.0 / max(zC, 1e-3);
	vec3 pRow3 = vec3(u_projectionMatrix[0][3], u_projectionMatrix[1][3], u_projectionMatrix[2][3]);
	vec2 pxPerAlong = ((mat3(u_projectionMatrix) * unitAlong).xy - ndc * dot(pRow3, unitAlong)) * (0.5 * invW * texSize);
	vec2 pxPerOrtho = ((mat3(u_projectionMatrix) * unitOrtho).xy - ndc * dot(pRow3, unitOrtho)) * (0.5 * invW * texSize);

	float unitSigX = length(vec2(pxPerAlong.x, pxPerOrtho.x));
	float unitSigY = length(vec2(pxPerAlong.y, pxPerOrtho.y));

	float sigmaNearX = sigmaNearW * unitSigX;
	float sigmaNearY = sigmaNearW * unitSigY;
	float sigmaFarX  = sigmaFarW  * unitSigX;
	float sigmaFarY  = sigmaFarW  * unitSigY;

	float maxSigLimit = max(maxKernelPx / 2.5, 1.0);

	// Account for maxSigLimit in effective world penumbra widths so medium blockers are not misclassified as contact shadows
	float maxUnitSig = max(max(unitSigX, unitSigY), 1e-4);
	float maxWorldW = maxSigLimit / (0.608 * maxUnitSig);
	float wNearEff = min(wNear, maxWorldW);
	float wFarEff  = min(wFar,  maxWorldW);
#if SSPCSS_STENCIL
	float multiLayer = hasSilhouetteSeparation ? smoothstep(1.60, 2.40, wFarEff / max(wNearEff, minWorldBlur)) : 0.0;
	float splitW = sqrt(max(wNearEff, minWorldBlur) * max(wFarEff, minWorldBlur));
	float wNearC = (gapNearC >= 0.0) ? min(sqrt(pow(sspcssPenumbraWorldWidth(gapNearC, rawLightDist, softRad, minBZ), 2.0) + minWorldBlur * minWorldBlur), maxWorldW) : -1.0;
	float wFarC  = (gapFarC  >= 0.0) ? min(sqrt(pow(sspcssPenumbraWorldWidth(gapFarC,  rawLightDist, softRad, minBZ), 2.0) + minWorldBlur * minWorldBlur), maxWorldW) : -1.0;
	bool overlapC = (multiLayer > 0.001 && stC == 129u && u_useSilhouette != 0 && seedHalfC.x >= 0.0)
		? isStencilOverlapEdge(pix, zC, zBand, seedHalfC, regMin, regMax, p22, p32)
		: false;
	evalStencilNearFar(stC, wNearC, wFarC, splitW, multiLayer, overlapC, hardNearC, hardFarC);
#else
	float multiLayer = (dNear >= 0.0 && dFar > 0.0) ? smoothstep(1.60, 2.40, wFarEff / max(wNearEff, minWorldBlur)) : 0.0;
#endif

	sigmaNearX = min(sigmaNearX, maxSigLimit);
	sigmaNearY = min(sigmaNearY, maxSigLimit);
	sigmaFarX  = min(sigmaFarX,  maxSigLimit);
	sigmaFarY  = min(sigmaFarY,  maxSigLimit);

	float sigmaMaxX = max(sigmaNearX, sigmaFarX);
	float inv2SigNearX = 0.5 / max(sigmaNearX * sigmaNearX, 0.25);
	float inv2SigFarX  = 0.5 / max(sigmaFarX  * sigmaFarX,  0.25);

	float radiusPx = ceil(2.5 * sigmaMaxX);
	int maxHalfTaps = clamp(u_softQuality + 4, 8, 20);
	bool useUniform = (radiusPx <= float(maxHalfTaps));
	int halfTaps = useUniform ? int(radiusPx) : maxHalfTaps;

	int offs[21];
	offs[0] = 0;
	for (int i = 1; i <= halfTaps; ++i) {
		if (useUniform) {
			offs[i] = i;
		} else {
			float t = float(i) / float(halfTaps);
			float pos = radiusPx * (0.25 * t + 0.75 * t * t);
			offs[i] = max(int(round(pos)), offs[i - 1] + 1);
		}
	}

	float w0 = halfTaps > 0 ? float(offs[1]) : 1.0;
	float sumNear = hardNearC * w0;
	float sumFar  = hardFarC  * w0;
	float sumWNear = w0;
	float sumWFar  = w0;

	float zTol = 0.08 + 0.005 * zC;
	float inv2ZTol2 = 0.5 / (zTol * zTol);

	for (int i = 1; i <= halfTaps; ++i) {
		int off = offs[i];
		int nextOff = (i < halfTaps) ? offs[i + 1] : (2 * off - offs[i - 1]);
		float wStep = 0.5 * float(nextOff - offs[i - 1]);
		float fo = float(off);
		float wGN = exp(-(fo * fo) * inv2SigNearX) * wStep;
		float wGF = exp(-(fo * fo) * inv2SigFarX)  * wStep;

		for (int s = -1; s <= 1; s += 2) {
			ivec2 q = clamp(pix + ivec2(s * off, 0), regMin, regMax);
			float dQ = texelFetch(u_depthTexture, q, 0).r;
			if (dQ >= 1.0)
				continue;
			float zQ = p32 / min(p22 + (2.0 * dQ - 1.0), -1e-5);
			float ndcQx = (float(q.x) + 0.5) * pixSize.x * 2.0 - 1.0;
			vec3 Q_v = vec3((ndcQx + p20) * zQ * invP00, ySlope * zQ, -zQ);
			float planeDist = abs(dot(N_v, Q_v - P_v));
			float wBilat = exp(-(planeDist * planeDist) * inv2ZTol2);
			if (wBilat < 1e-4)
				continue;

			float hN, hF;
#if SSPCSS_STENCIL
			uint stQ = texelFetch(u_stencilTexture, q, 0).r;
			float wNearQ = -1.0;
			float wFarQ = -1.0;
			bool overlapQ = false;
			if (multiLayer > 0.001 && stQ == 129u && u_useSilhouette != 0) {
				vec4 silQ = texelFetch(u_silhouetteTexture, clamp(q / 2, ivec2(0), silMax), 0);
				if (silQ.r < 2.5e4) {
					float lightDistQ = length(u_lightPosView - Q_v);
					float gapNearQ = max(lightDistQ - silQ.g, 0.05);
					float gapFarQ  = max(lightDistQ - silQ.r, 0.05);
					wNearQ = min(sqrt(pow(sspcssPenumbraWorldWidth(gapNearQ, lightDistQ, softRad, minBZ), 2.0) + minWorldBlur * minWorldBlur), maxWorldW);
					wFarQ  = min(sqrt(pow(sspcssPenumbraWorldWidth(gapFarQ,  lightDistQ, softRad, minBZ), 2.0) + minWorldBlur * minWorldBlur), maxWorldW);
					overlapQ = isStencilOverlapEdge(q, zQ, zBand, silQ.ba, regMin, regMax, p22, p32);
				}
			}
			evalStencilNearFar(stQ, wNearQ, wFarQ, splitW, multiLayer, overlapQ, hN, hF);
#else
			vec2 mQ = texelFetch(u_maskTexture, q, 0).rg;
			hN = mQ.x;
			hF = mQ.y;
#endif
			float wn = wGN * wBilat;
			float wf = wGF * wBilat;
			sumNear += hN * wn;
			sumFar  += hF * wf;
			sumWNear += wn;
			sumWFar  += wf;
		}
	}

	float packedSigNearY = (multiLayer > 0.001) ? -max(sigmaNearY, 1e-4) : sigmaNearY;
	FragColor = vec4(sumNear / sumWNear, sumFar / sumWFar, packedSigNearY, sigmaFarY);
}

#else

// SSPCSS Pass 1 (Vertical Separable Bilateral Gaussian Blur + exact min(litNear, litFar) overlap combination)
uniform sampler2D u_blurHTexture;
uniform sampler2D u_diagTexture;
uniform int u_hasDiag;
uniform int u_isStencil;

float combinePenumbraLayers(float litNear, float litFar, float layerSplit) {
	// Single-layer uses min(litNear, litFar) so no blocker ever double-darkens itself.
	// Multi-layer scales the separated near penumbra by the far penumbra brightness litFar,
	// preventing both over-brightening on dual overlaps and over-darkening notches.
	return mix(min(litNear, litFar), litNear * litFar, layerSplit);
}

void main() {
	vec2 texSize = vec2(textureSize(u_depthTexture, 0));
	vec2 pixSize = vec2(1.0) / texSize;
	vec2 uv = gl_FragCoord.xy * pixSize;
	ivec2 pix = ivec2(gl_FragCoord.xy);

	float invP00 = 1.0 / u_projectionMatrix[0][0];
	float invP11 = 1.0 / u_projectionMatrix[1][1];
	float p20 = u_projectionMatrix[2][0];
	float p21 = u_projectionMatrix[2][1];
	float p22 = u_projectionMatrix[2][2];
	float p32 = u_projectionMatrix[3][2];

	float depth = texelFetch(u_depthTexture, pix, 0).r;
	float zC = p32 / min(p22 + (2.0 * min(depth, 0.999999) - 1.0), -1e-5);
	vec2 ndc = uv * 2.0 - 1.0;
	float xSlope = (ndc.x + p20) * invP00;
	float ySlope = (ndc.y + p21) * invP11;
	vec3 P_v = vec3(xSlope * zC, ySlope * zC, -zC);

	// Uniform control flow normal reconstruction before any early return
	vec3 N_v = cross(dFdx(P_v), dFdy(P_v));
	if (depth >= 1.0) {
		FragColor = vec4(1.0, -1.0, 0.0, 1.0);
		return;
	}
	float nLen = length(N_v);
	N_v = nLen > 1e-8 ? N_v / nLen : normalize(-P_v);
	if (dot(N_v, -P_v) < 0.0)
		N_v = -N_v;

	float diagGap = -1.0;
	if (u_hasDiag != 0) {
		if (u_isStencil != 0) {
			ivec2 silMax = textureSize(u_diagTexture, 0) - ivec2(1);
			vec2 sil = texelFetch(u_diagTexture, clamp(pix / 2, ivec2(0), silMax), 0).rg;
			if (sil.r < 2.5e4)
				diagGap = max(length(u_lightPosView - P_v) - sil.r, 0.0);
		} else {
			diagGap = texelFetch(u_diagTexture, pix, 0).a;
		}
	}

	vec4 centerH = texelFetch(u_blurHTexture, pix, 0);
	float horizNear = centerH.r;
	float horizFar  = centerH.g;
	bool hasMultiLayer = (centerH.b < 0.0);
	float sigmaNearY = abs(centerH.b);
	float sigmaFarY  = centerH.a;

	float layerSplit = 0.0;
	if (hasMultiLayer) {
		layerSplit = smoothstep(1.60, 2.40, max(sigmaFarY, 1e-4) / max(sigmaNearY, 1e-4));
	}

	float sigmaMaxY = max(sigmaNearY, sigmaFarY);
	if (sigmaMaxY <= 0.05) {
		float litOut = combinePenumbraLayers(clamp(horizNear, 0.0, 1.0), clamp(horizFar, 0.0, 1.0), layerSplit);
		FragColor = vec4(litOut, diagGap, 0.0, 1.0);
		return;
	}

	ivec2 regMin = max(ivec2(u_region.xy), ivec2(0));
	ivec2 regMax = min(ivec2(u_region.zw), ivec2(texSize) - ivec2(1));

	float inv2SigNearY = 0.5 / max(sigmaNearY * sigmaNearY, 0.25);
	float inv2SigFarY  = 0.5 / max(sigmaFarY  * sigmaFarY,  0.25);

	float radiusPx = ceil(2.5 * sigmaMaxY);
	int maxHalfTaps = clamp(u_softQuality + 4, 8, 20);
	bool useUniform = (radiusPx <= float(maxHalfTaps));
	int halfTaps = useUniform ? int(radiusPx) : maxHalfTaps;

	int offs[21];
	offs[0] = 0;
	for (int i = 1; i <= halfTaps; ++i) {
		if (useUniform) {
			offs[i] = i;
		} else {
			float t = float(i) / float(halfTaps);
			float pos = radiusPx * (0.25 * t + 0.75 * t * t);
			offs[i] = max(int(round(pos)), offs[i - 1] + 1);
		}
	}

	float w0 = halfTaps > 0 ? float(offs[1]) : 1.0;
	float sumNear = horizNear * w0;
	float sumFar  = horizFar  * w0;
	float sumWNear = w0;
	float sumWFar  = w0;

	float zTol = 0.08 + 0.005 * zC;
	float inv2ZTol2 = 0.5 / (zTol * zTol);

	for (int i = 1; i <= halfTaps; ++i) {
		int off = offs[i];
		int nextOff = (i < halfTaps) ? offs[i + 1] : (2 * off - offs[i - 1]);
		float wStep = 0.5 * float(nextOff - offs[i - 1]);
		float fo = float(off);
		float wGN = exp(-(fo * fo) * inv2SigNearY) * wStep;
		float wGF = exp(-(fo * fo) * inv2SigFarY)  * wStep;

		for (int s = -1; s <= 1; s += 2) {
			ivec2 q = clamp(pix + ivec2(0, s * off), regMin, regMax);
			float dQ = texelFetch(u_depthTexture, q, 0).r;
			if (dQ >= 1.0)
				continue;
			float zQ = p32 / min(p22 + (2.0 * dQ - 1.0), -1e-5);
			float ndcQy = (float(q.y) + 0.5) * pixSize.y * 2.0 - 1.0;
			vec3 Q_v = vec3(xSlope * zQ, (ndcQy + p21) * zQ * invP11, -zQ);
			float planeDist = abs(dot(N_v, Q_v - P_v));
			float wBilat = exp(-(planeDist * planeDist) * inv2ZTol2);
			if (wBilat < 1e-4)
				continue;

			vec4 hQ = texelFetch(u_blurHTexture, q, 0);
			float nearTap = hQ.x;
			if (layerSplit > 0.001 && hQ.z >= 0.0) {
				float qIsFarOnly = smoothstep(1.60, 2.40, hQ.w / max(sigmaNearY, 1e-4));
				nearTap = mix(hQ.x, 1.0, layerSplit * qIsFarOnly);
			}
			float wn = wGN * wBilat;
			float wf = wGF * wBilat;
			sumNear += nearTap * wn;
			sumFar  += hQ.y * wf;
			sumWNear += wn;
			sumWFar  += wf;
		}
	}

	float litNear = clamp(sumNear / sumWNear, 0.0, 1.0);
	float litFar  = clamp(sumFar  / sumWFar,  0.0, 1.0);

	float shadowCoeff = combinePenumbraLayers(litNear, litFar, layerSplit);

	FragColor = vec4(shadowCoeff, diagGap, 0.0, 1.0);
}

#endif
