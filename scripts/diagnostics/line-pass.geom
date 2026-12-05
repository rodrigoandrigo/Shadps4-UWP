#version 450
layout(lines) in;
layout(line_strip, max_vertices=2) out;
in gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
} gl_in[];
out gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
};
layout(location=0) in vec4 color_in[];
layout(location=0) out vec4 color;
void main() {
    for (int i = 0; i < 2; ++i) {
        gl_Position = gl_in[i].gl_Position;
        gl_ClipDistance[0] = gl_in[i].gl_ClipDistance[0];
        gl_CullDistance[0] = gl_in[i].gl_CullDistance[0];
        gl_PrimitiveID = gl_PrimitiveIDIn;
        gl_ViewportIndex = 1;
        gl_Layer = 1;
        color = color_in[i];
        EmitVertex();
    }
    EndPrimitive();
}
