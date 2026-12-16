// Writes the color and the native optical depth of a rendered NHT view into the camera's color and
// depth buffers, using a triangle covering the viewport.

export const gsplatNhtCompositeVS = /* glsl */`
attribute vec3 vertex_position;

void main(void) {
    gl_Position = vec4(vertex_position.xy, 0.0, 1.0);
}
`;

export const gsplatNhtCompositePS = /* glsl */`
uniform highp sampler2D nhtColorMap;
uniform highp sampler2D nhtAuxMap;
uniform mat4 matrix_projection;
uniform float projectionFlipY;
// the target size and the size of the rendered view, smaller while the camera moves
uniform vec4 nhtSize;

void main(void) {
    ivec2 targetSize = ivec2(nhtSize.xy);
    ivec2 size = ivec2(nhtSize.zw);
    ivec2 p = ivec2(floor(gl_FragCoord.xy));
    // the view stores its rows top to bottom, the framebuffer bottom to top
    if (projectionFlipY > 0.0) {
        p.y = targetSize.y - 1 - p.y;
    }

    // the view stores sRGB encoded color, the camera's display encoding
    vec3 color;
    float depth;
    if (size == targetSize) {
        p = clamp(p, ivec2(0), size - 1);
        color = texelFetch(nhtColorMap, p, 0).rgb;
        depth = texelFetch(nhtAuxMap, p, 0).r;
    } else {
        // a scaled view: bilinear color, the nearest depth
        vec2 uv = (vec2(p) + 0.5) * nhtSize.zw / nhtSize.xy - 0.5;
        ivec2 p0 = ivec2(floor(uv));
        vec2 f = uv - floor(uv);
        ivec2 p00 = clamp(p0, ivec2(0), size - 1);
        ivec2 p11 = clamp(p0 + 1, ivec2(0), size - 1);
        vec3 top = mix(texelFetch(nhtColorMap, p00, 0).rgb, texelFetch(nhtColorMap, ivec2(p11.x, p00.y), 0).rgb, f.x);
        vec3 bottom = mix(texelFetch(nhtColorMap, ivec2(p00.x, p11.y), 0).rgb, texelFetch(nhtColorMap, p11, 0).rgb, f.x);
        color = mix(top, bottom, f.y);
        depth = texelFetch(nhtAuxMap, clamp(ivec2(round(uv)), ivec2(0), size - 1), 0).r;
    }
    gl_FragColor = vec4(color, 1.0);

    // the optical depth is the distance along the optical axis; uncovered pixels go to the far plane
    vec4 clip = matrix_projection * vec4(0.0, 0.0, -(depth > 0.0 ? depth : 1.0e20), 1.0);
    gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
}
`;
