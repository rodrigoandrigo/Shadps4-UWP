#version 450
layout(points) in;
layout(points, max_vertices=1) out;
in gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
} gl_in[];
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
};
layout(location=0) in vec4 color_in[];
layout(location=0) out vec4 color;
void main() {
    gl_Position = gl_in[0].gl_Position;
    gl_PointSize = gl_in[0].gl_PointSize;
    gl_ClipDistance[0] = gl_in[0].gl_ClipDistance[0];
    gl_CullDistance[0] = gl_in[0].gl_CullDistance[0];
    gl_PrimitiveID = gl_PrimitiveIDIn;
#ifdef VIEWPORT_LAYER
    gl_ViewportIndex = 1;
    gl_Layer = 1;
#endif
    color = color_in[0];
    EmitVertex();
    EndPrimitive();
}
