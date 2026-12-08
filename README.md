https://dl.acm.org/doi/epdf/10.1145/1836845.1836987


SSPCSS shadows
Screen-space percentage-closer soft shadows (SSPCSS) is a real-time rendering technique introduced in 2010 by Mahdi MohammadBagher and colleagues that speeds up soft shadow generation by moving shadow filtering and penumbra calculations into screen space instead of doing everything in light space. You can read the original poster paper on the ACM Digital Library Screen-space Percentage-Closer Soft Shadows page
or review standard NVIDIA Percentage-Closer Soft Shadows technical guide
for the underlying PCSS steps. 
HAL.science +3
How It Works

    Screen-space execution: Unlike classic Percentage-Closer Soft Shadows (PCSS), which evaluates samples directly in light/shadow-map space, SSPCSS performs key soft-shadow steps inside a screen-space rendering loop. 
    ACM Digital Library +1
    Auxiliary buffers: It relies on rendering auxiliary passes—such as a scene depth map, shadow map, and hard shadow map—to drive the soft-shadow calculation. 
    HAL.science
    Separable screen-space blur: It uses separable Gaussian filtering in screen space to soften shadow edges efficiently, especially when handling large area light sources. 
    ACM Digital Library

Key Benefits & Trade-Offs

    Better performance with large lights: Faster than traditional percentage-closer filtering approaches when light sources are wide. 
    HAL.science +1
    Higher-resolution shadow maps: Lets you use larger shadow maps without taking as big a performance hit. 
    HAL.science
    Deferred pipeline fit: Pairs naturally with deferred shading pipelines commonly used in video games. 
    HAL.science
    Viewpoint sensitivity: Because standard SSPCSS doesn't account for the angle between a surface normal and the viewing vector, soft-shadow width can shift depending on camera angle (a limitation follow-up work addresses with normal-aware anisotropic blurs). 
    ACM Digital Library



Integrating SSPCSS into a game engine works best in a deferred rendering pipeline by splitting shadow generation into four screen-space post-processing passes instead of heavy multi-tap shadow map lookups. 

1. Required Render Targets & Inputs
Before running the SSPCSS passes, your engine needs the following buffers ready:

    Scene Depth & Normals (G-Buffer): Standard camera-space depth and world/view-space normals.
    Light-Space Shadow Map: A standard 32-bit floating-point depth texture rendered from the light's perspective (R32_FLOAT or equivalent). 
    NVIDIA

2. The 4-Pass Shader Pipeline

    Hard Shadow & Penumbra Estimation Pass:
        Reconstruct world position from the camera depth buffer and project it into light space.
        Perform a single shadow map depth comparison to output a binary Hard Shadow Mask (0.0 or 1.0) into one channel (e.g., R).
        Run a lightweight blocker search in the shadow map to estimate average blocker depth (
        ⁠) and compute the penumbra ratio:
        Convert
        ⁠ from light-space units into a screen-space blur radius (in pixels) using the receiver's view-space depth and camera FOV, storing it in the second channel (G). 
        Cal Poly +1
    Horizontal Separable Gaussian Blur Pass:
        Sample the Hard Shadow Mask horizontally across the screen using the pixel radius stored in the G channel.
        Apply a bilateral weight using the G-Buffer depth and normals so shadow blur does not bleed across unrelated foreground/background edges.
    Vertical Separable Gaussian Blur Pass:
        Take the horizontally blurred texture and run a matching bilateral Gaussian pass vertically to produce the final smooth shadow factor.
    Deferred Lighting Pass:
        Sample the final blurred shadow texture when evaluating direct lighting for that light source.

3. Practical Implementation Tips

    Use bilateral weights: Without depth/normal edge-stopping during the separable blur, shadows on walls will bleed onto nearby characters or floors.
    Handle normal foreshortening: Standard SSPCSS uses isotropic screen-space radii, which can look too wide on surfaces viewed at grazing angles. Scale the horizontal and vertical blur radii by the projected surface normal (or tangent/bitangent vectors) in screen space to preserve contact-hardening perspective.
    Downsample for large penumbras: If your area lights produce very wide penumbras, running the blocker search and separable blur at half resolution with a bilateral upsample cuts GPU cost significantly.


    
