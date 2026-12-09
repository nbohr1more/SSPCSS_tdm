#pragma tdm_include "tdm_utils.glsl"
#pragma tdm_include "tdm_shadowstencilsoft_shared.glsl"

float g_ssabssDbgGap = -1.0;	// capture diagnostic: farthest blocker distance found by the depth search (-1 = none)
uniform float u_stencilSoftMaxBlur;	// r_stencilSoftMaxBlur

#define SSABSS_ROTATE_SAMPLES 1
#define SSABSS_MIN_SAMPLES 32
#define SSABSS_NO_BLOCKER_DIST_FRAC 0.75
#define SSABSS_TWO_PENUMBRAS 1
#define SSABSS_MIN_NARROW_SAMPLES 12
#define SSABSS_DEPTH_TOL_PER_RADIUS 0.03

// the hard shadow may come from the stencil buffer (usampler2D) or from a texture mask (sampler2D)
#ifndef SSABSS_MASK_SAMPLER
#define SSABSS_MASK_SAMPLER usampler2D
#endif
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
	float stTex = float(texture(stencilTexture, texCoord).r);
	return clamp(129.0 - stTex, 0.0, 1.0);
}

float interleavedGradientNoise(vec2 pixelPos) {
	vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
	return fract(magic.z * fract(dot(pixelPos, magic.xy)));
}

vec3 viewPosFromUvDepth(mat4 projectionMatrix, vec2 uv, float depth) {
	float zEye = depthToZ(projectionMatrix, depth);
	vec2 ndc = uv * 2.0 - 1.0;
	return vec3(
		(ndc.x + projectionMatrix[2][0]) * zEye / projectionMatrix[0][0],
		(ndc.y + projectionMatrix[2][1]) * zEye / projectionMatrix[1][1],
		-zEye
	);
}

// Symmetric screen-space cone blocker search for contact hardening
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
	float coneTan = clamp(lightRadius / max(rawLightDist, 8.0), 0.04, 0.25) * 0.4;

	for (int i = 0; i < steps; i++) {
		float frac = (float(i) + noise) / float(steps);
		float t = maxSearchDist * frac * sqrt(frac);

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

		float dz = (-Q_v.z) - (-B_v.z);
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

	vec2 uvMin = 0.5 * pixSize;
	vec2 uvMax = 1.0 - 0.5 * pixSize;
#ifdef SSABSS_REGION
	uvMin = max(uvMin, (SSABSS_REGION.xy + 0.5) * pixSize);
	uvMax = min(uvMax, (SSABSS_REGION.zw + 0.5) * pixSize);
#endif
	if (stencilMipmapsLevel.x >= 0) {
		uvMin = max(uvMin, (stencilMipmapsScissor.xy + 0.5) * pixSize);
		uvMax = min(uvMax, (stencilMipmapsScissor.zw + 0.5) * pixSize);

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
	float sumWeight = 1.0;
	if (softQuality == 0) {
		return clamp(stencil, 0.0, 1.0);
	}

	float ign = interleavedGradientNoise(gl_FragCoord.xy);
	float ign2 = interleavedGradientNoise(gl_FragCoord.xy + vec2(5.588238, 5.588238));
	float rawLightDist = max(length(objectToLight), 1e-3);
	float softRad = max(softRadius, 0.0);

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
	int blockerSteps = clamp(softQuality / 2, 4, 12);

	float searchRadius = max(softRadius, 0.1) * max(0.06, 0.005 * rawLightDist);
	vec2 occ = estimateContactBlockerDist(
		depthTexture, projectionMatrix,
		P_v, N_v, L_dir, rawLightDist,
		searchRadius, maxSearchDist, ign2, blockerSteps,
		uvMin, uvMax
	);
	g_ssabssDbgGap = occ.y;
	float dNear = occ.x;
	float dFar = occ.y;
	if (occ.x < 0.0) {
		dNear = dFar = SSABSS_NO_BLOCKER_DIST_FRAC * maxSearchDist;
	}

	float pixelWorldSize = abs(P_v.z) * 2.0 / (projectionMatrix[1][1] * texSize.y);
	float smMin = 2.0 * (texSize.y / 1080.0) * pixelWorldSize;

	float minBZ = max(0.06, 0.02 * rawLightDist);
	float blockerZNear = max(rawLightDist - dNear, minBZ);
	float blockerZFar  = max(rawLightDist - dFar,  minBZ);
	float rNear = softRad * max(0.06, 0.01 * blockerZNear);
	float rFar  = softRad * max(0.06, 0.01 * blockerZFar);
	float wNearRaw = rNear * dNear / blockerZNear;
	float wFarRaw  = rFar  * dFar  / blockerZFar;

	float wNearSM = sqrt(wNearRaw * wNearRaw + smMin * smMin);
	float wFarSM  = sqrt(wFarRaw  * wFarRaw  + smMin * smMin);
	float blurRadiusWorld = max(max(wNearSM, wFarSM), 1e-3);
	float narrowRatio = clamp(wNearSM / blurRadiusWorld, 0.0, 1.0);

	// SSABSS tangent-plane basis + light-grazing elongation in object space
	vec3 objL = objectToLight / rawLightDist;
	vec3 perpL = objectToLight - dot(objectToLight, N_o) * N_o;
	vec3 alongDirW = (dot(perpL, perpL) > 1e-6)
		? normalize(perpL)
		: normalize(cross(N_o, abs(N_o.z) < 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
	vec3 orthoDirW = cross(N_o, alongDirW);

	float NdotL = dot(objL, N_o);
	alongDirW *= blurRadiusWorld / max(NdotL, 0.25);
	orthoDirW *= blurRadiusWorld;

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

	float alongViewZ = (mv3 * alongDirW).z;
	float orthoViewZ = (mv3 * orthoDirW).z;

	float Z00 = -P_v.z;
	vec2 tanFovHalf = vec2(1.0 / projectionMatrix[0][0], 1.0 / projectionMatrix[1][1]);
	vec2 canonDerivs = 2.0 * Z00 * tanFovHalf;
	float depthTolFloor = 0.5 + SSABSS_DEPTH_TOL_PER_RADIUS * blurRadiusWorld;

	float avgSampleDist = computeMaxBlurAxisLength(texSize.y, 1.0, 6.0);
	int neededSamples = int(ceil(lenX * lenY / (avgSampleDist * avgSampleDist)));
	int numSamples = min(softQuality, max(SSABSS_MIN_SAMPLES, neededSamples));

	float rotAngle = 0.0;
#if SSABSS_ROTATE_SAMPLES
	rotAngle = ign * 6.2831853;
#endif

#if SSABSS_TWO_PENUMBRAS
	int numNarrow = numSamples;
	if (narrowRatio < 0.999)
		numNarrow = clamp(int(ceil(float(numSamples) * narrowRatio * narrowRatio)), min(SSABSS_MIN_NARROW_SAMPLES, numSamples), numSamples);
	float stencilNarrow = stencil;
	float sumWeightNarrow = 1.0;
#endif

	for (int i = 0; i < numSamples; i++) {
		float sampleRadius = sqrt((float(i) + 0.5) / float(numSamples));
		float sampleAngle = float(i) * 2.39996323 + rotAngle;
		vec2 s = sampleRadius * vec2(cos(sampleAngle), sin(sampleAngle));
		vec2 delta = s.x * alongDir + s.y * orthoDir;
		vec2 sampleTexCoord = clamp(baseTexCoord + delta, uvMin, uvMax);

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
		if (i < numNarrow) {
			stencilNarrow += st;
			sumWeightNarrow += weight;
		}
#endif
	}

	float result = stencil / sumWeight;
#if SSABSS_TWO_PENUMBRAS
	float litNarrow = stencilNarrow / sumWeightNarrow;
	result = min(result, litNarrow);
#endif
	return clamp(result, 0.0, 1.0);
}
