#version 450
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
    float gl_ClipDistance[1];
    float gl_CullDistance[1];
};
void main() {
    int vertex = gl_VertexIndex % 3;
    gl_Position = vec4(float(vertex) - 1.0, vertex == 1 ? 1.0 : -1.0, 0.0, 1.0);
    gl_PointSize = 2.25 + float(vertex);
    gl_ClipDistance[0] = 0.25 + float(vertex);
    gl_CullDistance[0] = 0.5 + float(vertex);
}
