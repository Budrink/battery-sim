// Layer 5 (Visualization): Procedural 3D primitive meshes (cube, cylinder,
// pillow-beveled pouch body, cone, sphere, and wireframe outlines).

#include "render_internal.hpp"

#include <cmath>
#include <cstddef>

namespace battery::render_detail {

void Mesh::upload(const std::vector<Vertex>& vertices, const std::vector<unsigned int>& indices,
                  GLenum draw_mode) {
    mode = draw_mode;
    index_count = static_cast<GLsizei>(indices.size());
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ebo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)), vertices.data(),
                 GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indices.size() * sizeof(unsigned int)),
                 indices.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, normal)));
    glEnableVertexAttribArray(7);
    glVertexAttribPointer(7, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, ink)));
    glBindVertexArray(0);
}

void Mesh::destroy() {
    if (ebo)
        glDeleteBuffers(1, &ebo);
    if (vbo)
        glDeleteBuffers(1, &vbo);
    if (vao)
        glDeleteVertexArrays(1, &vao);
    vao = vbo = ebo = 0;
    index_count = 0;
}

Mesh make_cube() {
    const std::array<glm::vec3, 8> corners = {
        glm::vec3{-0.5f, -0.5f, -0.5f}, glm::vec3{0.5f, -0.5f, -0.5f}, glm::vec3{0.5f, 0.5f, -0.5f},
        glm::vec3{-0.5f, 0.5f, -0.5f},  glm::vec3{-0.5f, -0.5f, 0.5f}, glm::vec3{0.5f, -0.5f, 0.5f},
        glm::vec3{0.5f, 0.5f, 0.5f},    glm::vec3{-0.5f, 0.5f, 0.5f},
    };
    struct Face {
        int a, b, c, d;
        glm::vec3 normal;
    };
    const std::array<Face, 6> faces = {{
        {0, 3, 2, 1, {0, 0, -1}},
        {4, 5, 6, 7, {0, 0, 1}},
        {0, 1, 5, 4, {0, -1, 0}},
        {3, 7, 6, 2, {0, 1, 0}},
        {0, 4, 7, 3, {-1, 0, 0}},
        {1, 2, 6, 5, {1, 0, 0}},
    }};
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (const auto& face : faces) {
        const unsigned int base = static_cast<unsigned int>(vertices.size());
        vertices.push_back({corners[face.a], face.normal});
        vertices.push_back({corners[face.b], face.normal});
        vertices.push_back({corners[face.c], face.normal});
        vertices.push_back({corners[face.d], face.normal});
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh make_box_outline() {
    std::vector<Vertex> vertices;
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x)
                vertices.push_back({{x - .5f, y - .5f, z - .5f}, {0, 0, 1}});
    std::vector<unsigned int> indices;
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned bit : {1u, 2u, 4u})
            if (!(i & bit)) {
                indices.push_back(i);
                indices.push_back(i | bit);
            }
    Mesh mesh;
    mesh.upload(vertices, indices, GL_LINES);
    return mesh;
}

Mesh make_cylinder(int segments, bool caps) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int index = 0; index <= segments; ++index) {
        const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
        const float x = 0.5f * std::cos(angle);
        const float y = 0.5f * std::sin(angle);
        const glm::vec3 normal = glm::normalize(glm::vec3{x, y, 0.0f});
        vertices.push_back({{x, y, -0.5f}, normal});
        vertices.push_back({{x, y, 0.5f}, normal});
    }
    for (int index = 0; index < segments; ++index) {
        const unsigned int base = static_cast<unsigned int>(index * 2);
        indices.insert(indices.end(), {base, base + 3, base + 1, base, base + 2, base + 3});
    }
    for (int cap = 0; caps && cap < 2; ++cap) {
        const float z = cap == 0 ? -0.5f : 0.5f;
        const glm::vec3 normal{0.0f, 0.0f, cap == 0 ? -1.0f : 1.0f};
        const unsigned int center = static_cast<unsigned int>(vertices.size());
        vertices.push_back({{0, 0, z}, normal});
        for (int index = 0; index <= segments; ++index) {
            const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
            vertices.push_back({{0.5f * std::cos(angle), 0.5f * std::sin(angle), z}, normal});
        }
        for (int index = 0; index < segments; ++index) {
            const unsigned int a = center + 1 + static_cast<unsigned int>(index);
            const unsigned int b = a + 1;
            if (cap == 0)
                indices.insert(indices.end(), {center, b, a});
            else
                indices.insert(indices.end(), {center, a, b});
        }
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh make_cylinder_outline(int segments) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int cap = 0; cap < 2; ++cap)
        for (int i = 0; i < segments; ++i) {
            const float a = 2 * pi * i / segments;
            vertices.push_back(
                {{.5f * std::cos(a), .5f * std::sin(a), cap ? .5f : -.5f}, {0, 0, cap ? 1.f : -1.f}});
            indices.insert(indices.end(),
                           {unsigned(cap * segments + i), unsigned(cap * segments + (i + 1) % segments)});
        }
    Mesh mesh;
    mesh.upload(vertices, indices, GL_LINES);
    return mesh;
}

Mesh make_cone(int segments) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int index = 0; index <= segments; ++index) {
        const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
        const float x = 0.5f * std::cos(angle);
        const float y = 0.5f * std::sin(angle);
        const glm::vec3 side_normal = glm::normalize(glm::vec3{x, y, 0.25f});
        vertices.push_back({{x, y, -0.5f}, side_normal});
        vertices.push_back({{0.0f, 0.0f, 0.5f}, side_normal});
    }
    for (int index = 0; index < segments; ++index) {
        const unsigned int base = static_cast<unsigned int>(index * 2);
        indices.insert(indices.end(), {base, base + 2, base + 1});
    }
    const unsigned int center = static_cast<unsigned int>(vertices.size());
    vertices.push_back({{0, 0, -0.5f}, {0, 0, -1}});
    for (int index = 0; index <= segments; ++index) {
        const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
        vertices.push_back({{0.5f * std::cos(angle), 0.5f * std::sin(angle), -0.5f}, {0, 0, -1}});
    }
    for (int index = 0; index < segments; ++index) {
        const unsigned int a = center + 1 + static_cast<unsigned int>(index);
        indices.insert(indices.end(), {center, a + 1, a});
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh make_sphere(int slices, int stacks) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int stack = 0; stack <= stacks; ++stack) {
        const float v = static_cast<float>(stack) / static_cast<float>(stacks);
        const float phi = pi * (v - 0.5f);
        const float z = 0.5f * std::sin(phi);
        const float radius = 0.5f * std::cos(phi);
        for (int slice = 0; slice <= slices; ++slice) {
            const float theta = 2.0f * pi * static_cast<float>(slice) / static_cast<float>(slices);
            const glm::vec3 position{radius * std::cos(theta), radius * std::sin(theta), z};
            vertices.push_back({position, glm::normalize(position)});
        }
    }
    for (int stack = 0; stack < stacks; ++stack) {
        for (int slice = 0; slice < slices; ++slice) {
            const unsigned int a = static_cast<unsigned int>(stack * (slices + 1) + slice);
            const unsigned int b = a + static_cast<unsigned int>(slices + 1);
            indices.insert(indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

// Pillow-beveled pouch body in unit box [-0.5, 0.5]^3 (thin axis = X, wide = Y, height = Z).
// Leaves perimeter room for the flat heat-sealed laminate flange collar.
Mesh make_pouch_body() {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    auto push_quad = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d) {
        const glm::vec3 n = glm::normalize(glm::cross(b - a, c - a));
        const unsigned int base = static_cast<unsigned int>(vertices.size());
        vertices.push_back({a, n});
        vertices.push_back({b, n});
        vertices.push_back({c, n});
        vertices.push_back({d, n});
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    };

    const float x_hi = 0.50f;
    const float x_lo = 0.09f;
    const float y_in = 0.40f;
    const float y_out = 0.46f;
    const float z_bot_in = -0.42f;
    const float z_bot_out = -0.465f;
    const float z_top_in = 0.37f;
    const float z_top_out = 0.43f;

    for (int side = 0; side < 2; ++side) {
        const float sx = side == 0 ? 1.0f : -1.0f;
        const float xh = sx * x_hi;
        const float xl = sx * x_lo;
        glm::vec3 i0{xh, -y_in, z_bot_in};
        glm::vec3 i1{xh, y_in, z_bot_in};
        glm::vec3 i2{xh, y_in, z_top_in};
        glm::vec3 i3{xh, -y_in, z_top_in};

        glm::vec3 o0{xl, -y_out, z_bot_out};
        glm::vec3 o1{xl, y_out, z_bot_out};
        glm::vec3 o2{xl, y_out, z_top_out};
        glm::vec3 o3{xl, -y_out, z_top_out};

        if (side == 0) {
            push_quad(i0, i1, i2, i3);
            push_quad(o0, o1, i1, i0);
            push_quad(o1, o2, i2, i1);
            push_quad(o2, o3, i3, i2);
            push_quad(o3, o0, i0, i3);
        } else {
            push_quad(i3, i2, i1, i0);
            push_quad(i0, i1, o1, o0);
            push_quad(i1, i2, o2, o1);
            push_quad(i2, i3, o3, o2);
            push_quad(i3, i0, o0, o3);
        }
    }
    glm::vec3 p0{x_lo, -y_out, z_bot_out}, p1{x_lo, y_out, z_bot_out}, p2{x_lo, y_out, z_top_out},
        p3{x_lo, -y_out, z_top_out};
    glm::vec3 n0{-x_lo, -y_out, z_bot_out}, n1{-x_lo, y_out, z_bot_out}, n2{-x_lo, y_out, z_top_out},
        n3{-x_lo, -y_out, z_top_out};
    push_quad(n0, n1, p1, p0);
    push_quad(n1, n2, p2, p1);
    push_quad(n2, n3, p3, p2);
    push_quad(n3, n0, p0, p3);

    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

} // namespace battery::render_detail
