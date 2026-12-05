#version 450
layout(location=0) in vec4 color;
layout(location=0) out vec4 result;
void main() {
#ifdef MATCH_LINE_COLORS
    vec4 expected = gl_PrimitiveID == 0 ? vec4(1,0,0,1) : vec4(0,0,1,1);
    result = color == expected ? color : vec4(1,0,1,1);
#elif defined(MATCH_POINT_COLORS)
    vec4 expected = gl_PrimitiveID == 0 ? vec4(1,0,0,1) : gl_PrimitiveID == 1 ? vec4(0,1,0,1) : gl_PrimitiveID == 2 ? vec4(0,0,1,1) : gl_PrimitiveID == 7 ? vec4(0,1,1,1) : vec4(1,1,1,1);
    result = color == expected ? color : vec4(1,0,1,1);
#else
    result = color.g > 0.5 ? vec4(float(gl_PrimitiveID & 1),float((gl_PrimitiveID >> 1) & 1),float((gl_PrimitiveID >> 2) & 1),1.0) : vec4(1,0,1,1);
#endif
    if (!gl_FrontFacing)
        result = vec4(1,0,1,1);
}
