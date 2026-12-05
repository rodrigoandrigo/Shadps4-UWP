#version 450
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
};
layout(location=0) out vec4 color;
void main() {
#ifdef HALF_VIEWPORT
    const vec2 centers[8] = vec2[8](vec2(2.5,8.5), vec2(6.5,8.5), vec2(12.5,8.5), vec2(18.0,8.5), vec2(8.5,8.5), vec2(8.5,8.5), vec2(8.5,8.5), vec2(9.5,3.5));
    const float viewport_width = 16.0;
#else
    const vec2 centers[8] = vec2[8](vec2(4.5,8.5), vec2(12.5,8.5), vec2(24.5,8.5), vec2(36.0,8.5), vec2(16.5,8.5), vec2(16.5,8.5), vec2(16.5,8.5), vec2(20.5,3.5));
    const float viewport_width = 32.0;
#endif
    const float sizes[8] = float[8](1.0,3.0,5.0,32.0,7.0,7.0,7.0,3.0);
    int id = gl_VertexIndex;
    float w = id == 7 ? 2.0 : 1.0;
    gl_Position = vec4(centers[id] * vec2(2.0/viewport_width, -2.0/16.0) + vec2(-1.0,1.0), id == 4 ? -0.25 : 0.5, 1.0) * w;
    gl_PointSize = sizes[id];
    gl_ClipDistance[0] = id == 5 ? -1.0 : 1.0;
    gl_CullDistance[0] = id == 6 ? -1.0 : 1.0;
    color = id == 0 ? vec4(1,0,0,1) : id == 1 ? vec4(0,1,0,1) : id == 2 ? vec4(0,0,1,1) : id == 7 ? vec4(0,1,1,1) : vec4(1,1,1,1);
}
