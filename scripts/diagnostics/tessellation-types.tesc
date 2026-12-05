#version 450
layout(vertices=3) out;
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
} gl_out[];
layout(location=1) out uvec4 words[][2];
layout(location=3) patch out ivec2 signed_words;
layout(location=4) patch out mat2x3 matrix_value[2];
layout(location=8) patch out uvec2 grid[2][2];
layout(location=12) patch out float scalar_values[12];
layout(location=24) patch out int scalar_signed[5];
layout(location=29) patch out uint scalar_unsigned[3];
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    gl_out[gl_InvocationID].gl_PointSize = gl_in[gl_InvocationID].gl_PointSize + 1.0;
    gl_out[gl_InvocationID].gl_ClipDistance[0] = gl_in[gl_InvocationID].gl_ClipDistance[0] + 0.25;
    gl_out[gl_InvocationID].gl_CullDistance[0] = gl_in[gl_InvocationID].gl_CullDistance[0] + 0.5;
    for (uint i = 0u; i < 2u; ++i)
        words[gl_InvocationID][i] = uvec4(0xffffffffu - i, 0x80000001u + i, uint(gl_InvocationID) * 2u + i, 0x7fffffffu - i);
    if (gl_InvocationID == 0) {
        signed_words = ivec2(-2147483647, -37);
        for (int i = 0; i < 12; ++i)
            scalar_values[i] = float(i) * 0.25 - 1.5;
        scalar_values[0] = uintBitsToFloat(0x80000000u);
        scalar_values[1] = uintBitsToFloat(0x7fc12345u);
        for (int i = 0; i < 5; ++i)
            scalar_signed[i] = -2147483000 + i;
        for (uint i = 0u; i < 3u; ++i)
            scalar_unsigned[i] = 0xfffffff0u + i;
        matrix_value[0] = mat2x3(1.25, -2.5, 3.75, 4.5, 5.25, -6.5);
        matrix_value[1] = mat2x3(-7.25, 8.5, -9.75, 10.5, -11.25, 12.5);
        for (uint a = 0u; a < 2u; ++a)
            for (uint b = 0u; b < 2u; ++b)
                grid[a][b] = uvec2(0x80000100u + a * 2u + b, a * 2u + b);
        gl_TessLevelOuter[0] = 3.0;
        gl_TessLevelOuter[1] = 3.0;
        gl_TessLevelOuter[2] = 3.0;
        gl_TessLevelInner[0] = 3.0;
    }
#ifdef CONTROL_BARRIER
    barrier();
#endif
}
