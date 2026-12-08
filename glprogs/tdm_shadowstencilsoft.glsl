#pragma tdm_include "tdm_utils.glsl"
#pragma tdm_include "tdm_shadowstencilsoft_shared.glsl"
#pragma tdm_include "tdm_poissondisk.glsl"  // note: adds uniforms (u_softShadowsDiskStencil selects the disk, see r_softShadowsDisk)

#ifdef SSABSS_PREGAP
// stencil_penumbra pre-pass (r_shadows 1 only): R = nearest, G = farthest blocker distance found per pixel (-1 = none)
uniform sampler2D u_penumbraTexture;
uniform int u_ssabssPregap;
// 1 = u_penumbraTexture holds the blocker pre-pass (not the wedge buffer)
uniform float u_ssabssMerge;	// r_softShadowsBlockerMerge: 0 = nearest of the nearest / farthest of the farthest, 1 = mean of the nearest, 2 = smallest nearest, 3 = mean of the nearest and mean of the farthest
#endif
float g_ssabssDbgGap = -1.0;	// capture diagnostic: farthest blocker distance found by the depth search (-1 = none)
uniform float u_stencilSoftMaxBlur;	// r_stencilSoftMaxBlur
uniform float u_ssabssMinAngle;	// r_softShadowsWedgeMinAngle: the same angular floor of the light radius as in the wedges
uniform float u_ssabssBlockerSteps;	// r_softShadowsBlockerSteps (0 = quality based)
uniform float u_ssabssBlockerRelax;	// r_softShadowsBlockerRelax
uniform float u_ssabssBlockerBias;	// r_softShadowsBlockerBias: scale of the depth bias of the blocker search
uniform float u_ssabssBlockerCone;	// r_softShadowsBlockerCone: scale of the cone angle of the blocker search
uniform float u_ssabssFallback;	// r_softShadowsScreenFallback: width as fraction of the fitted cap when no blocker is found
uniform float u_ssabssFarBlend;	// r_softShadowsScreenFarBlend: weight of the blend towards the no-blocker width (fallback * cap) for far blockers
uniform float u_ssabssMinBlurPx;	// r_softShadowsScreenMinBlurPx: floor of the blur radius in pixels at 1080p (scaled with the resolution, like the wedges)
uniform float u_ssabssOverlapDarken;	// r_softShadowsOverlapDarken: extra darkness of taps covered by several shadow volumes (the stencil value above 128 counts them)
uniform float u_ssabssBlurQuad;	// r_softShadowsScreenBlurQuad: 0 = max(physical, floor), 1 = sqrt(physical^2 + floor^2) (wedges: physical penumbra + a fixed blur)
uniform float u_ssabssWidthScale;	// calibration: a disk blur of radius r makes a transition ~2r wide, wedges make exactly the physical width
uniform float u_penumbraCapScale;	// r_softShadowsPenumbraCap
uniform float u_viewHalfDist;	// r_softShadowsViewHalfDist

// Set to 0 if you prefer static sample pattern over per-pixel IGN rotation
#define SSABSS_ROTATE_SAMPLES 1
// The sample disk is chosen at run time by the cvar r_softShadowsDisk (u_softShadowsDiskStencil):
// Vogel (golden angle) disk generated in the shader: any prefix of the samples is evenly spread, which allows to use fewer samples for small footprints
// and the narrow penumbra to be the first samples of the same disk; or the precomputed Poisson disk (u_softShadowsSamples): always all samples,
// the narrow penumbra are the samples within its radius
#define SSABSS_MIN_SAMPLES 32
// penumbra when no blocker was found in the depth buffer (it may be off-screen or hidden), as fraction of the search distance:
#define SSABSS_NO_BLOCKER_DIST_FRAC 0.75
// several overlapping casters: narrow (nearest blocker) and wide (farthest blocker) combined with exact min
#define SSABSS_TWO_PENUMBRAS 1
#define SSABSS_MIN_NARROW_SAMPLES 12
// the tolerance of depth difference between receiver plane and sample grows with the blur radius (world units per world unit)
#define SSABSS_DEPTH_TOL_PER_RADIUS 0.03

// the hard shadow may come from the stencil buffer (usampler2D) or from a texture mask (sampler2D)
#ifndef SSABSS_MASK_SAMPLER
#define SSABSS_MASK_SAMPLER usampler2D
#endif
// fragment depth and 1/w
#ifndef SSABSS_FRAG_Z
#define SSABSS_FRAG_Z gl_FragCoord.z
#endif
#ifndef SSABSS_FRAG_W
#define SSABSS_FRAG_W gl_FragCoord.w
#endif

float fetchStencilShadowTexture(sampler2D maskTexture, vec2 texCoord) {
	return clamp(texture(maskTexture, texCoord).r, 0.0, 1.0);
}
float fetchStencilShadowTexture(usampler2D stencilTexture, vec2 texCoord) {
	// the stencil is cleared to 128, every volume covering the pixel adds 1: lit <= 128, shadowed > 128 -> clean binary [0, 1]
	float stTex = float(texture(stencilTexture, texCoord).r);
	return clamp(129.0 - stTex, 0.0, 1.0);
}

float interleavedGradientNoise(vec2 pixelPos) {
	vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
	return fract(magic.z * fract(dot(pixelPos, magic.xy)));
}

vec3 viewPosFromUvDepth(mat4 projectionMatrix, vec2 uv, float depth) {
	// depthToZ returns positive eye distance (-Z_view)
	float zEye = depthToZ(projectionMatrix, depth);
	vec2 ndc = uv * 2.0 - 1.0;
	return vec3(
		(ndc.x + projectionMatrix[2][0]) * zEye / projectionMatrix[0][0],
		(ndc.y + projectionMatrix[2][1]) * zEye / projectionMatrix[1][1],
		-zEye
	);
}

// Symmetric screen-space cone blocker search for contact hardening
// Returns (distance to the closest blocker, distance to the farthest blocker found), or (-1, -1) if no blocker was found.
// Only the surfaces visible in the depth buffer can be found, so "not found" does not mean "no occluder".
vec2 estimateContactBlockerDist(
	sampler2D depthTexture, mat4 projectionMatrix,
	vec3 P_v, vec3 N_v, vec3 L_dir, float rawLightDist,
	float lightRadius, float maxSearchDist, float noise, int steps,
	vec2 uvMin, vec2 uvMax
) {
	vec3 up = abs(L_dir.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
	vec3 w1 = normalize(cross(L_dir, up));
	vec3 w2 = cross(L_dir, w1);

	float minBlockerDist = 1e9;
	float maxBlockerDist = 0.0;
	// Angular spread lets both shadowed pixels and adjacent outer-penumbra pixels detect contact blockers
	float coneTan = clamp(lightRadius / max(rawLightDist, 8.0), 0.04, 0.25) * (u_ssabssBlockerCone > 0.0 ? u_ssabssBlockerCone : 1.0);

	for (int i = 0; i < steps; i++) {
		float frac = (float(i) + noise) / float(steps);
		float t = maxSearchDist * frac * sqrt(frac); // frac^1.5: denser near contact seam

		float angle = 2.3999632 * float(i) + noise * 6.2831853;
		float spread = t * coneTan * (0.25 + 0.75 * frac);
		vec3 Q_v = P_v + t * L_dir + spread * (cos(angle) * w1 + sin(angle) * w2);

		vec4 clip = projectionMatrix * vec4(Q_v, 1.0);
		if (clip.w <= 0.0)
			continue;
		vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
		if (any(lessThan(uv, uvMin)) || any(greaterThan(uv, uvMax)))
			continue;

		float sceneDepth = textureLod(depthTexture, uv, 0.0).r;
		vec3 B_v = viewPosFromUvDepth(projectionMatrix, uv, sceneDepth);

		float dz = (-Q_v.z) - (-B_v.z); // > 0 means ray stepped behind visible scene surface
		float bias = (0.012 * (-P_v.z) + 0.04 * t) * (u_ssabssBlockerBias > 0.0 ? u_ssabssBlockerBias : 1.0);
		vec3 diff = B_v - P_v;
		float dist3D = length(diff);

		if (dz > bias && dist3D < maxSearchDist) {
			// Require blocker to rise above the receiver's tangent plane (avoids curved self-hardening)
			// and to lie on the light's side of the receiver (a surface which is merely closer to the camera is no blocker)
			// r_softShadowsBlockerRelax: surfaces which face the camera but not the light (the far side of a blocker, seen in the depth buffer
			// instead of the side facing the light) are accepted too, and the distance is measured along the ray to the light
			float along = dot(L_dir, diff);
			bool relax = u_ssabssBlockerRelax > 0.0;
			if (dot(N_v, diff) > 0.08 * dist3D && along > (relax ? 0.15 : 0.5) * dist3D) {
				float dd = relax ? along : dist3D;
				minBlockerDist = min(minBlockerDist, dd);
				maxBlockerDist = max(maxBlockerDist, dd);
			}
		}
	}

	return minBlockerDist < 1e8 ? vec2(minBlockerDist, maxBlockerDist) : vec2(-1.0);
}

float computeStencilSoftShadow(
	SSABSS_MASK_SAMPLER stencilTexture, sampler2D depthTexture,
	vec3 objectToLight, vec3 objectNormal,
	mat4 modelViewMatrix, mat4 projectionMatrix,
	int softQuality, float softRadius,
	sampler2D stencilMipmapsTexture, ivec2 stencilMipmapsLevel, vec4 stencilMipmapsScissor
) {
	vec2 texSize = vec2(textureSize(stencilTexture, 0));
	vec2 pixSize = vec2(1.0, 1.0) / texSize;
	vec2 baseTexCoord = gl_FragCoord.xy * pixSize;

	// UV clamp bounds (keeps taps inside light scissor when mipmaps/scissor are active)
	vec2 uvMin = 0.5 * pixSize;
	vec2 uvMax = 1.0 - 0.5 * pixSize;
#ifdef SSABSS_REGION
	// the mask holds valid data only inside the rectangle written by the mask pass (inclusive pixel bounds): outside it is stale data of other lights
	uvMin = max(uvMin, (SSABSS_REGION.xy + 0.5) * pixSize);
	uvMax = min(uvMax, (SSABSS_REGION.zw + 0.5) * pixSize);
#endif
	if (stencilMipmapsLevel.x >= 0) {
		// stencilMipmapsScissor = exact filled texel rectangle (inclusive)
		// taps must stay inside it, but not inside the (coarser) tile-aligned rectangle
		uvMin = max(uvMin, (stencilMipmapsScissor.xy + 0.5) * pixSize);
		uvMax = min(uvMax, (stencilMipmapsScissor.zw + 0.5) * pixSize);

		// mipmap texels are valid only for tiles intersecting the scissor: clamp to centers of the border tiles
		float tileSize = float(1 << stencilMipmapsLevel.x);
		vec2 tileMinCenter = (floor(stencilMipmapsScissor.xy / tileSize) + 0.5) * tileSize;
		vec2 tileMaxCenter = (floor(stencilMipmapsScissor.zw / tileSize) + 0.5) * tileSize;
		vec2 pixelCoords = clamp(gl_FragCoord.xy, tileMinCenter, tileMaxCenter);
		vec2 mipmapsFullSize = textureSize(stencilMipmapsTexture, 0) * (1 << stencilMipmapsLevel.y);
		float mipmapValue = textureLod(
			stencilMipmapsTexture,
			pixelCoords / mipmapsFullSize,
			stencilMipmapsLevel.x - stencilMipmapsLevel.y
		).r;
		if (mipmapValue == 0.0)
			return 0.0;
		else if (mipmapValue == 1.0)
			return 1.0;
	}

	float stencil = fetchStencilShadowTexture(stencilTexture, baseTexCoord);
	float centerStencil = stencil;
	float sumWeight = 1.0;
	if (softQuality == 0) {
		return clamp(stencil, 0.0, 1.0);
	}

	float ign = interleavedGradientNoise(gl_FragCoord.xy);
	// decorrelated from the one used for rotation of the samples
	float ign2 = interleavedGradientNoise(gl_FragCoord.xy + vec2(5.588238, 5.588238));
	float rawLightDist = max(length(objectToLight), 1e-3);
	float lightRadius = softRadius * u_lightRadiusScale;

	// View-space reconstruction & screen-space contact hardening
	vec3 P_v = viewPosFromUvDepth(projectionMatrix, baseTexCoord, SSABSS_FRAG_Z);
	mat3 mv3 = mat3(modelViewMatrix);
	vec3 N_v = normalize(mv3 * objectNormal);
	vec3 N_o = normalize(objectNormal);
	if (dot(N_v, -P_v) < 0.0) {
		N_v = -N_v;
		N_o = -N_o;
	}
	vec3 L_dir = normalize(mv3 * objectToLight);

	const float MAX_CONTACT_DIST = 52.0;
	float maxSearchDist = min(MAX_CONTACT_DIST, rawLightDist * 0.75);
	int blockerSteps = u_ssabssBlockerSteps > 0.0 ? clamp(int(u_ssabssBlockerSteps), 1, 32) : clamp(softQuality / 2, 4, 16);

#ifdef SSABSS_MASK_GAP
	// shadow maps: the exact distance from the blocker to the receiver was found in the mask pass (G channel), no depth buffer search
	vec2 occ = vec2(-1.0);
	{
		float maskGap = texture(stencilTexture, baseTexCoord).g;
		if (maskGap >= 0.0)
			occ = vec2(maskGap);
	}
#else
	vec2 occ = vec2(-1.0);
#ifdef SSABSS_PREGAP
	if (u_ssabssPregap != 0) {
		// merge the blockers found by the neighbouring pixels (each has different noise) that lie on the same surface
		ivec2 c = ivec2(gl_FragCoord.xy);
		ivec2 hiC = textureSize(u_penumbraTexture, 0) - ivec2(1);
		float zc = abs(P_v.z);
		float dn = 1e9;
		float df = -1.0;
		float sumN = 0.0;
		float sumF = 0.0;
		float cntN = 0.0;
		for (int j = -2; j <= 2; ++j) {
			for (int i = -2; i <= 2; ++i) {
				ivec2 q = clamp(c + ivec2(i, j), ivec2(0), hiC);
				vec2 g = texelFetch(u_penumbraTexture, q, 0).rg;
				if (g.x < 0.0)
					continue;
				float zq = depthToZ(projectionMatrix, texelFetch(depthTexture, q, 0).r);
				if (abs(zq - zc) > 0.02 * zc + 0.5)
					continue;
				dn = min(dn, g.x);
				df = max(df, g.y);
				sumN += g.x;
				sumF += g.y;
				cntN += 1.0;
			}
		}
		if (df >= 0.0) {
			// one blocker distance for both penumbras (like the shadow map mask: exact single gap), the farthest of the neighbours
			// often belongs to another caster and widened the penumbra
			// mode 3: where two casters overlap, the penumbra of the union of their shadows is the wider one (the nested half planes of the lights disk),
			// which is the one of the farthest blocker from the receiver: the narrow penumbra comes from the nearest blocker, the wide one from the farthest
			if (u_ssabssMerge > 2.5)
				occ = vec2(sumN / cntN, sumF / cntN);
			else if (u_ssabssMerge > 1.5)
				occ = vec2(dn);
			else if (u_ssabssMerge > 0.5)
				occ = vec2(sumN / cntN);
			else
				occ = vec2(dn, df);
		}
	} else
#endif
	{
		occ = estimateContactBlockerDist(
			depthTexture, projectionMatrix,
			P_v, N_v, L_dir, rawLightDist,
			lightRadius, maxSearchDist, ign2, blockerSteps,
			uvMin, uvMax
		);
	}
#endif
	g_ssabssDbgGap = occ.y;
	float dNear = occ.x;
	float dFar = occ.y;
	if (occ.x < 0.0) {
		dNear = dFar = SSABSS_NO_BLOCKER_DIST_FRAC * maxSearchDist * max(u_ssabssFallback, 0.0);
	}
	// Physical penumbra width matching wedges: max(R, minAngle * blockerZ) * gap / blockerZ
	float lrPhys = softRadius * u_lightRadiusScale;
	float pixelWorldSize = abs(P_v.z) * 2.0 / (projectionMatrix[1][1] * texSize.y);
	float smMin = u_ssabssMinBlurPx * (texSize.y / 1080.0) * pixelWorldSize;
	float smClampMax = u_penumbraCapScale > 0.0 ? u_penumbraCapScale * max(0.03 * lrPhys * u_ssabssWidthScale * rawLightDist, smMin) : 1e4;

	float blockerZNear = max(rawLightDist - dNear, 0.25 * rawLightDist);
	float blockerZFar  = max(rawLightDist - dFar,  0.25 * rawLightDist);
	float lrNear = max(lrPhys, u_ssabssMinAngle * blockerZNear) * u_ssabssWidthScale;
	float lrFar  = max(lrPhys, u_ssabssMinAngle * blockerZFar)  * u_ssabssWidthScale;
	float wNearRaw = lrNear * dNear / blockerZNear;
	float wFarRaw  = lrFar  * dFar  / blockerZFar;

	float quadW = clamp(u_ssabssBlurQuad, 0.0, 1.0);
	wNearRaw = mix(wNearRaw, sqrt(wNearRaw * wNearRaw + smMin * smMin), quadW);
	wFarRaw  = mix(wFarRaw,  sqrt(wFarRaw  * wFarRaw  + smMin * smMin), quadW);
	float wNearSM = clamp(wNearRaw, smMin, smClampMax);
	float wFarSM  = clamp(wFarRaw,  smMin, smClampMax);
	float blurRadiusWorld = max(max(wNearSM, wFarSM), 1e-3);
	float narrowRatio = clamp(wNearSM / blurRadiusWorld, 0.0, 1.0);

	// farther from the viewer the shadows are harder: the blur is halved at u_viewHalfDist from the viewer (0 = off)
	if (u_viewHalfDist > 0.0)
		blurRadiusWorld = max(blurRadiusWorld / (1.0 + max(-P_v.z, 0.0) / u_viewHalfDist), 1e-3);

	// 3. SSABSS tangent-plane basis + light-grazing elongation in object space
	vec3 objL = objectToLight / rawLightDist;
	vec3 perpL = objectToLight - dot(objectToLight, N_o) * N_o;
	vec3 alongDirW = (dot(perpL, perpL) > 1e-6)
		? normalize(perpL)
		: normalize(cross(N_o, abs(N_o.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
	vec3 orthoDirW = cross(N_o, alongDirW);

	float NdotL = dot(objL, N_o);
	alongDirW *= blurRadiusWorld / max(NdotL, 0.25);
	orthoDirW *= blurRadiusWorld;

	// Convert both vectors into screen UV space via exact clip-space derivative
	mat4 modelViewProjectionMatrix = projectionMatrix * modelViewMatrix;
	vec2 alongDir = (mat3(modelViewProjectionMatrix) * alongDirW).xy;
	vec2 orthoDir = (mat3(modelViewProjectionMatrix) * orthoDirW).xy;
	vec3 mvpRow3 = vec3(modelViewProjectionMatrix[0][3], modelViewProjectionMatrix[1][3], modelViewProjectionMatrix[2][3]);
	float along_w = dot(mvpRow3, alongDirW);
	float ortho_w = dot(mvpRow3, orthoDirW);

	vec2 thisNdc = 2.0 * baseTexCoord - vec2(1.0);
	alongDir -= thisNdc * along_w;
	orthoDir -= thisNdc * ortho_w;
	alongDir *= SSABSS_FRAG_W * 0.5;
	orthoDir *= SSABSS_FRAG_W * 0.5;

	// 4. Enforce mipmap upper bound on each axis separately (the elongated axis must not shrink the other one)
	// and a minimum 0.75px AA floor on each axis
	float lenX = length(alongDir * texSize);
	float lenY = length(orthoDir * texSize);
	float maxBlurAxisLength = computeMaxBlurAxisLength(texSize.y, softQuality, u_stencilSoftMaxBlur);

	float scaleAlong = min(1.0, maxBlurAxisLength / max(lenX, 1e-5));
	float scaleOrtho = min(1.0, maxBlurAxisLength / max(lenY, 1e-5));
	alongDir *= scaleAlong;
	alongDirW *= scaleAlong;
	lenX *= scaleAlong;
	orthoDir *= scaleOrtho;
	orthoDirW *= scaleOrtho;
	lenY *= scaleOrtho;

	const float MIN_AXIS_PX = 0.75;
	if (lenX > 1e-5 && lenX < MIN_AXIS_PX) {
		alongDir *= MIN_AXIS_PX / lenX;
		lenX = MIN_AXIS_PX;
	} else if (lenX <= 1e-5) {
		alongDir = vec2(MIN_AXIS_PX, 0.0) * pixSize;
		lenX = MIN_AXIS_PX;
	}
	if (lenY > 1e-5 && lenY < MIN_AXIS_PX) {
		orthoDir *= MIN_AXIS_PX / lenY;
		lenY = MIN_AXIS_PX;
	} else if (lenY <= 1e-5) {
		orthoDir = vec2(0.0, MIN_AXIS_PX) * pixSize;
		lenY = MIN_AXIS_PX;
	}

	// View-space Z deltas of the tangent vectors (for silhouette-safe analytic plane depth check)
	float alongViewZ = (mv3 * alongDirW).z;
	float orthoViewZ = (mv3 * orthoDirW).z;

	float Z00 = -P_v.z;
	vec2 tanFovHalf = vec2(1.0 / projectionMatrix[0][0], 1.0 / projectionMatrix[1][1]);
	vec2 canonDerivs = 2.0 * Z00 * tanFovHalf;
	float depthTolFloor = 0.5 + SSABSS_DEPTH_TOL_PER_RADIUS * blurRadiusWorld;

	// 5. Number of samples: the footprint is an ellipse, sample density is one per avgSampleDist^2 pixels
	bool vogel = u_softShadowsDiskStencil != 0;
	int numSamples = softQuality;
	if (vogel) {
		// any prefix of a Vogel disk is evenly spread: use fewer samples for small footprints
		float avgSampleDist = computeMaxBlurAxisLength(texSize.y, 1.0, 6.0);	// sample density does not depend on the cvar
		int neededSamples = int(ceil(lenX * lenY / (avgSampleDist * avgSampleDist)));
		numSamples = min(softQuality, max(SSABSS_MIN_SAMPLES, neededSamples));
	}

	float rotAngle = 0.0;
#if SSABSS_ROTATE_SAMPLES
	rotAngle = ign * 6.2831853;
#endif
	float cRot = cos(rotAngle);
	float sRot = sin(rotAngle);

#if SSABSS_TWO_PENUMBRAS
	// Vogel disk is ordered by radius: the first samples cover the inner disk. Area ratio = narrowRatio^2
	// (the Poisson disk is not ordered: its narrow samples are the ones within the radius narrowRatio)
	int numNarrow = numSamples;
	if (vogel && narrowRatio < 0.999)
		numNarrow = clamp(int(ceil(float(numSamples) * narrowRatio * narrowRatio)), min(SSABSS_MIN_NARROW_SAMPLES, numSamples), numSamples);
	// the Vogel disk always has at least SSABSS_MIN_NARROW_SAMPLES narrow samples (numSamples if fewer): the Poisson disk gets the same by a radius which covers as many
	float narrowRatio2 = max(narrowRatio * narrowRatio, u_softShadowsDiskMinNarrowR2);
	float stencilNarrow = stencil;
	float sumWeightNarrow = 1.0;
#endif

	for (int i = 0; i < numSamples; i++) {
		vec2 s;
		if (vogel) {
			float sampleRadius = sqrt((float(i) + 0.5) / float(numSamples));
			float sampleAngle = float(i) * 2.39996323 + rotAngle;
			s = sampleRadius * vec2(cos(sampleAngle), sin(sampleAngle));
		} else {
			s = u_softShadowsSamples[i];
			s = vec2(cRot * s.x - sRot * s.y, sRot * s.x + cRot * s.y);
		}
		vec2 delta = s.x * alongDir + s.y * orthoDir;
		vec2 sampleTexCoord = clamp(baseTexCoord + delta, uvMin, uvMax);

		// Analytic tangent-plane depth change (avoids dFdx/dFdy spikes at silhouette edges)
		float Zdiff = depthToZ(projectionMatrix, textureLod(depthTexture, sampleTexCoord, 0.0).r) - Z00;
		float tangentZdiff = -(s.x * alongViewZ + s.y * orthoViewZ);
		float deg45diff = dot(canonDerivs, abs(delta));
		float ZdiffTol = max(abs(tangentZdiff) * 0.4 + deg45diff * 0.18, depthTolFloor);

		float err = max(abs(Zdiff - tangentZdiff) - ZdiffTol * 0.5, 0.0);
		float q = err / ZdiffTol;
		float weight = exp(-q * q);

		float st = fetchStencilShadowTexture(stencilTexture, sampleTexCoord) * weight;
		stencil += st;
		sumWeight += weight;
#if SSABSS_TWO_PENUMBRAS
		if (vogel ? (i < numNarrow) : (dot(s, s) <= narrowRatio2)) {
			stencilNarrow += st;
			sumWeightNarrow += weight;
		}
#endif
	}

	float result = stencil / sumWeight;
#if SSABSS_TWO_PENUMBRAS
	// Exact mathematical min in brightness between narrow and wide penumbras
	float litNarrow = stencilNarrow / sumWeightNarrow;
	result = min(result, litNarrow);
#endif
	return clamp(result, 0.0, 1.0);
}
