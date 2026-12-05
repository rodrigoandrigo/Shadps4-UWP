#version 450
out gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
};
layout(location=0) out vec4 color;
void main() {
    const vec2 positions[4] = vec2[4](vec2(2.0,4.5),vec2(14.0,4.5),vec2(14.0,11.5),vec2(2.0,11.5));
    int id = gl_VertexIndex;
    float w = id >= 2 ? 2.0 : 1.0;
    gl_Position = vec4(positions[id] * vec2(2.0/16.0,-2.0/16.0) + vec2(-1,1),0.5,1.0) * w;
    gl_ClipDistance[0] = 1.0;
    gl_CullDistance[0] = 1.0;
    color = id < 2 ? vec4(1,0,0,1) : vec4(0,0,1,1);
}
