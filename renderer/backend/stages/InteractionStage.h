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
#pragma once

#include "renderer/tr_local.h"

class GLSLProgram;
class FrameBuffer;
class idImageScratch;
class TiledCustomMipmapStage;

enum DrawSurfaceList {
	DSL_GLOBAL,
	DSL_LOCAL,
	DSL_TRANSLUCENT,
};

class InteractionStage {
public:
	InteractionStage();

	void Init();
	void Shutdown();

	bool ShouldDrawLight( const viewLight_t *vLight ) const;

	void DrawInteractions( const viewDef_t *viewDef, const viewLight_t *vLight, DrawSurfaceList list, const TiledCustomMipmapStage *stencilShadowMipmaps );

	// r_shadows 3 wedges buffer (null = not available); r_shadows 1 half-res JFA silhouette distances
	idImage *penumbraImage = nullptr;
	idImage *silhouetteImage = nullptr;
	bool shadowCaptureMode = false;	// r_shadowCapture: interactions output the shadow term only
	void ResetScreenSoftCache() { screenSoftCachedLight = nullptr; }

private:
	struct Uniforms;

	GLSLProgram *stencilInteractionShader = nullptr;
	GLSLProgram *shadowMapInteractionShader = nullptr;
	GLSLProgram *ambientInteractionShader = nullptr;
	GLSLProgram *interactionShader = nullptr;

	Uniforms *uniforms = nullptr;
	idList<idVec2> poissonSamples;
	idList<idVec2> maskPoisson;	// sparse samples of the shadow map mask pass

	// Unified separable SSPCSS pipeline (for both stencil r_shadows 1 and shadow maps r_shadows 2):
	// Pass 1 (shadow maps only): maskShader -> maskImage (RGBA16F: hardNear, hardFar, dNear, dFar)
	// Pass 2 (H): blurHMapShader / blurHStencilShader -> blurHImage (RGBA16F: horizNear, horizFar, sigmaNearY, sigmaFarY)
	// Pass 3 (V): blurVShader -> softImage (RG16F: min(litNear, litFar), dFar)
	GLSLProgram *maskShader = nullptr;
	GLSLProgram *blurHMapShader = nullptr;
	GLSLProgram *blurHStencilShader = nullptr;
	GLSLProgram *blurVShader = nullptr;
	idImageScratch *maskImage = nullptr;
	idImageScratch *blurHImage = nullptr;
	idImageScratch *softImage = nullptr;
	FrameBuffer *maskFbo = nullptr;
	FrameBuffer *blurHFbo = nullptr;
	FrameBuffer *softFbo = nullptr;
	int screenSoftWidth = -1, screenSoftHeight = -1;
	bool screenSoftReady = false;	// soft image holds the current light
	const viewLight_t *screenSoftCachedLight = nullptr;
	void ShutdownScreenSoft();
	void InitScreenSoft( int width, int height );
	bool FillScreenSoftShadow( const viewDef_t *viewDef, const viewLight_t *vLight, const TiledCustomMipmapStage *stencilShadowMipmaps );

	const viewDef_t *viewDef = nullptr;
	const viewLight_t *vLight = nullptr;

	void LoadInteractionShader(GLSLProgram *shader, const idStr &baseName);
	void BindShadowTexture( const TiledCustomMipmapStage *stencilShadowMipmaps );
	void ChooseInteractionProgram( const viewLight_t *vLight, bool translucent, int &lightFlags );
	void ProcessSingleSurface( const viewLight_t *vLight, const shaderStage_t *lightStage, const drawSurf_t *surf, int lightFlags );
	void PrepareDrawCommand( drawInteraction_t *inter, int lightFlags );
	void SetupLightProperties( drawInteraction_t *inter, const viewLight_t *vLight, const shaderStage_t *lightStage, const drawSurf_t *surf );

	void PreparePoissonSamples();
};
