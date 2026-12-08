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

// Blocker pre-pass for soft stencil shadows (r_shadows 1):
// Resolves nearest/farthest blocker gaps using JFA silhouette distances + compact post-JFA bilateral centroid sampling,
// falling back to r_softShadowsQuality-scaled depth-buffer ray search where shadow volumes have no CPU silhouette buffer.
// Output RGBA16F: R = dNear, G = dFar, B = primary caster gap (-1 = none), A = 1.0.

uniform float u_lightRadiusScale;	// shared with wedges (r_softShadowsLightRadiusScale)
#pragma tdm_include "tdm_utils.glsl"
#pragma tdm_include "tdm_shadowstencilsoft.glsl"

in vec2 var_TexCoord;
out vec4 FragColor;

uniform sampler2D u_depthTexture;
uniform mat4 u_projectionMatrix;
uniform vec3 u_lightPosView;	// light origin in view space
uniform float u_softRadius;
uniform int u_softQuality;
uniform sampler2D u_silhouetteTexture;	// RGBA16F JFA result: R = min dist from light, G = max dist from light, BA = source pixel
uniform int u_useSilhouette;
uniform int u_silhouetteDiv;
uniform int u_smoothPx;			// r_softShadowsSilhouetteSmooth: radius in full-res pixels for post-JFA bilateral centroid sampling (0 = off)
uniform float u_closeDist;		// r_softShadowsSilhouetteCloseDist
uniform float u_closeDiff;		// r_softShadowsSilhouetteCloseDiff
uniform float u_closePx;		// r_softShadowsSilhouetteClosePx

void main() {
	vec2 texSize = vec2(textureSize(u_depthTexture, 0));
	vec2 pixSize = vec2(1.0) / texSize;
	vec2 uv = gl_FragCoord.xy * pixSize;
	float depth = texelFetch(u_depthTexture, ivec2(gl_FragCoord.xy), 0).r;

	if (depth >= 1.0) {
		FragColor = vec4(-1.0, -1.0, -1.0, 1.0);
		return;
	}

	vec3 P_v = viewPosFromUvDepth(u_projectionMatrix, uv, depth);
	vec3 N_v = cross(dFdx(P_v), dFdy(P_v));
	float nLen = length(N_v);
	N_v = nLen > 1e-8 ? N_v / nLen : normalize(-P_v);
	if (dot(N_v, -P_v) < 0.0)
		N_v = -N_v;

	vec3 toLight = u_lightPosView - P_v;
	float rawLightDist = max(length(toLight), 1e-3);
	vec3 L_dir = toLight / rawLightDist;

	float ign2 = interleavedGradientNoise(gl_FragCoord.xy + vec2(5.588238, 5.588238));
	float lightRadius = u_softRadius * u_lightRadiusScale;
	float maxSearchDist = min(52.0, rawLightDist * 0.75);
	int blockerSteps = u_ssabssBlockerSteps > 0.0 ? clamp(int(u_ssabssBlockerSteps), 1, 32) : clamp(u_softQuality / 2, 4, 16);

	float dNear = -1.0;
	float dFar = -1.0;
	float gapPrimary = -1.0;

	if (u_useSilhouette != 0) {
		ivec2 sc = ivec2(gl_FragCoord.xy) / u_silhouetteDiv;
		ivec2 szS = textureSize(u_silhouetteTexture, 0);
		ivec2 szD = textureSize(u_depthTexture, 0);
		sc = clamp(sc, ivec2(0), szS - ivec2(1));
		vec4 sd = texelFetch(u_silhouetteTexture, sc, 0);

		if (sd.r < 2.5e4 && sd.b >= 0.0 && sd.b < 2.5e4) {
			// Primary silhouette boundary: sd.r = closest to light -> largest gap; sd.g = farthest from light -> smallest gap
			float gapPrimFar = max(rawLightDist - sd.r, 0.05);
			float gapPrimNear = max(rawLightDist - sd.g, 0.05);
			gapPrimary = gapPrimFar;
			dNear = gapPrimNear;
			dFar = gapPrimFar;

			// Post-JFA compact 4-tap bilateral centroid sampler on the already-flooded silhouette buffer:
			// eliminates Voronoi cell boundaries cleanly with zero holes while keeping dNear contact-hardened.
			if (u_smoothPx > 0) {
				float zc = abs(P_v.z);
				float rBuf = float(u_smoothPx) / float(u_silhouetteDiv);
				float ang = 6.2831853 * ign2;
				float cA = cos(ang);
				float sA = sin(ang);
				const vec2 dirs[4] = vec2[4](
					vec2( 1.0,  0.0),
					vec2( 0.0,  1.0),
					vec2(-1.0,  0.0),
					vec2( 0.0, -1.0)
				);

				float sumW = 1.0;
				float sumLogFar = log(gapPrimFar);
				float sumLogNear = log(gapPrimNear);
				float farMax = gapPrimFar;
				float nearMin = gapPrimNear;

				for (int i = 0; i < 4; ++i) {
					vec2 rotDir = vec2(cA * dirs[i].x - sA * dirs[i].y, sA * dirs[i].x + cA * dirs[i].y);
					ivec2 qBuf = clamp(sc + ivec2(round(rotDir * rBuf)), ivec2(0), szS - ivec2(1));
					vec4 st = texelFetch(u_silhouetteTexture, qBuf, 0);
					if (st.r >= 2.5e4 || st.b < 0.0 || st.b >= 2.5e4)
						continue;

					ivec2 fp = clamp(qBuf * u_silhouetteDiv + ivec2(u_silhouetteDiv / 2), ivec2(0), szD - ivec2(1));
					float zt = abs(depthToZ(u_projectionMatrix, texelFetch(u_depthTexture, fp, 0).r));
					if (abs(zt - zc) > 0.02 * zc + 0.5)
						continue;

					float gf = max(rawLightDist - st.r, 0.05);
					float gn = max(rawLightDist - st.g, 0.05);
					sumLogFar += log(gf);
					sumLogNear += log(gn);
					sumW += 1.0;
					farMax = max(farMax, gf);
					nearMin = min(nearMin, gn);
				}

				if (sumW > 1.0) {
					float farCent = exp(sumLogFar / sumW);
					float nearCent = exp(sumLogNear / sumW);
					// Anchor dNear tightly so nearby far casters never erase contact sharpness;
					// smoothly bias dFar toward farMax where two boundaries meet so Voronoi seams dissolve seamlessly.
					float conflict = smoothstep(0.25, 1.0, abs(log(max(farMax, 0.05) / max(nearMin, 0.05))));
					float farTarget = mix(farCent, farMax, 0.5 * conflict);
					float nearTarget = min(gapPrimNear, nearCent);

					float wC = 1.0;
					if (u_closeDist > 0.0) {
						vec3 B_v = P_v + L_dir * max(gapPrimNear, 0.0);
						float camDist = max(length(P_v), length(B_v));
						float close = 1.0 - smoothstep(u_closeDist, 2.0 * u_closeDist, camDist);
						float D = max(abs(log(max(nearTarget, 0.05) / gapPrimNear)), abs(log(max(farTarget, 0.05) / gapPrimFar)));
						float other = smoothstep(u_closeDiff, 2.0 * u_closeDiff, D);
						float d1 = length(vec2(sc) - sd.ba) * float(u_silhouetteDiv);
						float deep = smoothstep(u_closePx, 2.0 * u_closePx, d1);
						wC = 1.0 - close * (1.0 - other * deep);
					}
					dNear = exp(mix(log(gapPrimNear), log(max(nearTarget, 0.05)), wC));
					dFar  = exp(mix(log(gapPrimFar),  log(max(farTarget,  0.05)), wC));
				}
			}
		}
	}

	if (dNear < 0.0) {
		vec2 occ = estimateContactBlockerDist(
			u_depthTexture, u_projectionMatrix,
			P_v, N_v, L_dir, rawLightDist,
			lightRadius, maxSearchDist, ign2, blockerSteps,
			0.5 * pixSize, vec2(1.0) - 0.5 * pixSize
		);
		dNear = occ.x;
		dFar = occ.y;
		gapPrimary = occ.x;
	}

	FragColor = vec4(dNear, dFar, gapPrimary, 1.0);
}
