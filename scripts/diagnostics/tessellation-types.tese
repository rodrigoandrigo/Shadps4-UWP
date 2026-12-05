#version 450
#ifdef POINT_MODE
layout(triangles, equal_spacing, ccw, point_mode) in;
#else
layout(triangles, equal_spacing, ccw) in;
#endif
in gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
#ifdef MISMATCHED_BUILTIN
    float gl_ClipDistance[2];
#else
    float gl_ClipDistance[1];
#endif
    float gl_CullDistance[1];
} gl_in[];
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
    float gl_ClipDistance[2];
    float gl_CullDistance[2];
};
#ifdef MISMATCHED_INPUT
layout(location=1) in ivec4 words[][2];
#else
layout(location=1) in uvec4 words[][2];
#endif
layout(location=3) patch in ivec2 signed_words;
layout(location=4) patch in mat2x3 matrix_value[2];
#ifdef MISMATCHED_ARRAY
layout(location=8) patch in uvec2 grid[1][4];
#else
layout(location=8) patch in uvec2 grid[2][2];
#endif
layout(location=0) out vec4 color;
layout(location=12) patch in float scalar_values[12];
layout(location=24) patch in int scalar_signed[5];
layout(location=29) patch in uint scalar_unsigned[3];
void main() {
    gl_Position = gl_in[0].gl_Position * gl_TessCoord.x + gl_in[1].gl_Position * gl_TessCoord.y + gl_in[2].gl_Position * gl_TessCoord.z;
    gl_PointSize = 4.5;
    gl_ClipDistance[0] = 1.0;
    gl_CullDistance[0] = 1.0;
#ifdef NEGATIVE_CLIP
    gl_ClipDistance[1] = -1.0;
#else
    gl_ClipDistance[1] = 1.0;
#endif
#ifdef NEGATIVE_CULL
    gl_CullDistance[1] = -1.0;
#else
    gl_CullDistance[1] = 1.0;
#endif
    bool valid = signed_words.x == -2147483647 && signed_words.y == -37;
    valid = valid && floatBitsToUint(scalar_values[0]) == 0x80000000u && floatBitsToUint(scalar_values[1]) == 0x7fc12345u;
    for (int i = 2; i < 12; ++i)
        valid = valid && scalar_values[i] == float(i) * 0.25 - 1.5;
    for (int i = 0; i < 5; ++i)
        valid = valid && scalar_signed[i] == -2147483000 + i;
    for (uint i = 0u; i < 3u; ++i)
        valid = valid && scalar_unsigned[i] == 0xfffffff0u + i;
    for (uint cp = 0u; cp < 3u; ++cp)
        valid = valid && gl_in[cp].gl_PointSize == 3.25 + float(cp) && gl_in[cp].gl_ClipDistance[0] == 0.5 + float(cp) && gl_in[cp].gl_CullDistance[0] == 1.0 + float(cp);
    for (uint cp = 0u; cp < 3u; ++cp)
        for (uint i = 0u; i < 2u; ++i)
            valid = valid && uvec4(words[cp][i]) == uvec4(0xffffffffu - i, 0x80000001u + i, cp * 2u + i, 0x7fffffffu - i);
    valid = valid && matrix_value[0] == mat2x3(1.25, -2.5, 3.75, 4.5, 5.25, -6.5);
    valid = valid && matrix_value[1] == mat2x3(-7.25, 8.5, -9.75, 10.5, -11.25, 12.5);
#ifdef MISMATCHED_ARRAY
    valid = valid && grid[0][0].x == 0x80000100u;
#else
    for (uint a = 0u; a < 2u; ++a)
        for (uint b = 0u; b < 2u; ++b)
            valid = valid && grid[a][b] == uvec2(0x80000100u + a * 2u + b, a * 2u + b);
#endif
    color = valid ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);
}
