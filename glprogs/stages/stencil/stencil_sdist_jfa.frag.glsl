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

// Jump flooding:
//   Attachment 0 (FragColor): spatially nearest silhouette edge (near-v_dist, far-v_dist in final pass, seedX, seedY)
//   Attachment 1 (FragFar):   widest-penumbra (smallest v_dist) silhouette edge within its penumbra reach
// The first pass converts G (stored as minus the distance, because of MIN blending) back to positive
// and computes each seed's screen-space penumbra reach in half-res pixels.

#pragma tdm_include "tdm_utils.glsl"

uniform sampler2D u_src;
uniform sampler2D u_srcFar;
uniform sampler2D u_depthTexture;
uniform usampler2D u_stencilTexture;
uniform mat4 u_projectionMatrix;
uniform vec3 u_lightPosView;
uniform float u_softRadius;
uniform float u_maxFarReachHalf;
uniform int u_step;
uniform int u_first;
uniform int u_last;
uniform ivec4 u_bounds;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 FragFar;

bool touchesLitBoundary( ivec2 sf0, ivec2 stMax ) {
	for ( int dy = -1; dy <= 2; ++dy ) {
		int sy = clamp( sf0.y + dy, 0, stMax.y );
		for ( int dx = -1; dx <= 2; ++dx ) {
			int sx = clamp( sf0.x + dx, 0, stMax.x );
			if ( texelFetch( u_stencilTexture, ivec2( sx, sy ), 0 ).r <= 128u )
				return true;
		}
	}
	return false;
}

void main() {
	ivec2 p = ivec2( gl_FragCoord.xy );
	ivec2 sz = textureSize( u_src, 0 );
	ivec2 depthSz = textureSize( u_depthTexture, 0 );
	ivec2 stMax = textureSize( u_stencilTexture, 0 ) - ivec2( 1 );
	ivec2 bMin = max( u_bounds.xy, ivec2( 0 ) );
	ivec2 bMax = min( u_bounds.zw, sz );

	vec4 bestNear = vec4( 3e4, 3e4, 3e4, 3e4 );
	float bestNearD2 = 1e30;

	vec4 bestFar = vec4( 3e4, 3e4, 3e4, 3e4 );
	float bestFarD2 = 1e30;

	float invP00 = 1.0 / u_projectionMatrix[0][0];
	float invP11 = 1.0 / u_projectionMatrix[1][1];
	float p20 = u_projectionMatrix[2][0];
	float p21 = u_projectionMatrix[2][1];
	float p22 = u_projectionMatrix[2][2];
	float p32 = u_projectionMatrix[3][2];
	float softRad = max( u_softRadius, 0.0 );
	float stepMargin = ( u_last != 0 ) ? 0.0 : float( u_step ) * 0.5;

	for ( int j = -1; j <= 1; ++j ) {
		for ( int i = -1; i <= 1; ++i ) {
			ivec2 q = p + ivec2( i, j ) * u_step;
			if ( q.x < bMin.x || q.y < bMin.y || q.x >= bMax.x || q.y >= bMax.y )
				continue;

			vec4 v = texelFetch( u_src, q, 0 );
			if ( v.r < 2.5e4 && v.b >= 0.0 && v.b < 2.5e4 ) {
				if ( u_first != 0 )
					v.g = -v.g;
				vec2 d = v.ba - vec2( p );
				float d2 = dot( d, d );
				bool acceptNear = ( u_first == 0 ) || touchesLitBoundary( ivec2( v.ba ) * 2, stMax );
				if ( acceptNear && d2 < bestNearD2 ) {
					bestNearD2 = d2;
					bestNear = v;
				}

				if ( u_first != 0 ) {
					ivec2 seedFull = clamp( ivec2( v.ba ) * 2 + ivec2( 1 ), ivec2( 0 ), depthSz - ivec2( 1 ) );
					float dSeed = texelFetch( u_depthTexture, seedFull, 0 ).r;
					if ( dSeed < 1.0 ) {
						float zSeed = p32 / min( p22 + ( 2.0 * dSeed - 1.0 ), -1e-5 );
						vec2 ndcSeed = ( ( vec2( seedFull ) + 0.5 ) / vec2( depthSz ) ) * 2.0 - 1.0;
						vec3 P_seed = vec3( ( ndcSeed.x + p20 ) * zSeed * invP00, ( ndcSeed.y + p21 ) * zSeed * invP11, -zSeed );
						float rawLightDist = max( length( u_lightPosView - P_seed ), 1e-3 );
						float gapFar = max( rawLightDist - v.r, 0.0 );
						float bZ = max( v.r, max( 0.06, 0.005 * rawLightDist ) );
						float wFar = softRad * max( 0.06, 0.01 * bZ ) * gapFar / bZ;
						float pixHalfW = abs( zSeed ) * 2.0 * invP11 / float( sz.y );
						float reachHalf = clamp( ( 1.52 * 2.2 * wFar ) / max( pixHalfW, 1e-5 ) + 3.0, 3.0, u_maxFarReachHalf );
						float maxR = reachHalf + stepMargin;
						if ( d2 <= maxR * maxR ) {
							if ( v.r < bestFar.r - 1e-3 || ( abs( v.r - bestFar.r ) <= 1e-3 && d2 < bestFarD2 ) ) {
								bestFar = vec4( v.r, reachHalf, v.b, v.a );
								bestFarD2 = d2;
							}
						}
					}
				}
			}

			if ( u_first == 0 ) {
				vec4 vf = texelFetch( u_srcFar, q, 0 );
				if ( vf.r < 2.5e4 && vf.b >= 0.0 && vf.b < 2.5e4 ) {
					vec2 df = vf.ba - vec2( p );
					float df2 = dot( df, df );
					float maxR = vf.g + stepMargin;
					if ( df2 <= maxR * maxR ) {
						if ( vf.r < bestFar.r - 1e-3 || ( abs( vf.r - bestFar.r ) <= 1e-3 && df2 < bestFarD2 ) ) {
							bestFar = vf;
							bestFarD2 = df2;
						}
					}
				}
			}
		}
	}

	if ( u_last != 0 ) {
		float farDist = ( bestFar.r < 2.5e4 ) ? bestFar.r : bestNear.r;
		FragColor = vec4( bestNear.g, farDist, bestNear.b, bestNear.a );
	} else {
		FragColor = bestNear;
		FragFar = bestFar;
	}
}
