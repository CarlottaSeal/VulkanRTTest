#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query   : require
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 1)  uniform accelerationStructureEXT topLevelAS;
layout(set = 0, binding = 2)  uniform CameraUBO {
    vec4 eye_aspect;
    vec4 forward_fovTan;
    vec4 right_pad;
    vec4 up_pad;
    vec4 misc;
} cam;
layout(set = 0, binding = 3)  readonly buffer Positions    { float p[]; }  pbuf;
layout(set = 0, binding = 4)  readonly buffer Indices      { uint  i[]; }  ibuf;
layout(set = 0, binding = 5)  readonly buffer MatColors    { float c[]; }  matbuf;
layout(set = 0, binding = 6)  readonly buffer TriMatIds    { uint  m[]; }  trimat;
layout(set = 0, binding = 7)  uniform sampler2D textures[64];
layout(set = 0, binding = 8)  readonly buffer MatTexSlot   { int   s[]; }  matslot;
layout(set = 0, binding = 9)  readonly buffer UVCoords     { float uv[]; } uvbuf;
layout(set = 0, binding = 10) readonly buffer UVIdx        { uint  i[]; }  uvidx;
layout(set = 0, binding = 11) readonly buffer MatNormalSlot{ int   s[]; }  matnslot;
layout(set = 0, binding = 12) readonly buffer Lights       { vec4  d[]; }  lbuf;
// Reservoir slot = 12 ints: lightIdx, wsum, M, pad, normal.xyz, depth,
// hitWorld.xyz, pHat-at-acceptance.
layout(set = 0, binding = 13) buffer Reservoirs0           { int   d[]; }  resA;
layout(set = 0, binding = 14) buffer Reservoirs1           { int   d[]; }  resB;
layout(set = 0, binding = 16, rgba8) uniform image2D albedoImage;
layout(set = 0, binding = 17, r32ui) uniform uimage2D matIdImage;
layout(set = 0, binding = 18, r32f)  uniform image2D  depthImage;
// GI reservoir slot = 12 ints: xs.xyz, wsum, ns.xyz, M, Lo.xyz,
// pHat-at-acceptance. xs/ns = sample point on the bounce, Lo = its
// outgoing radiance toward the visible point.
layout(set = 0, binding = 19) buffer GIReservoirs0         { int   d[]; }  giResA;
layout(set = 0, binding = 20) buffer GIReservoirs1         { int   d[]; }  giResB;

layout(location = 0) rayPayloadInEXT vec3 payloadColor;
hitAttributeEXT vec2 attribs;

vec3 fetchVert(uint idx) { return vec3(pbuf.p[idx*3+0], pbuf.p[idx*3+1], pbuf.p[idx*3+2]); }
vec2 fetchUV  (uint idx) { return vec2(uvbuf.uv[idx*2+0], uvbuf.uv[idx*2+1]); }
vec3 fetchMatColor(uint id) { return vec3(matbuf.c[id*3+0], matbuf.c[id*3+1], matbuf.c[id*3+2]); }

uint wangHash(uint x) {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}
float frand(inout uint s) { s = wangHash(s); return float(s) / 4294967296.0; }

struct Reservoir {
    int   lightIdx;
    float wsum;
    int   M;
    vec3  normal;
    float depth;
    vec3  hitWorld;
    float pHatStored;
};

void rUpdate(inout Reservoir r, int idx, float w, float pHat, inout uint rng) {
    r.wsum += w;
    r.M    += 1;
    if (frand(rng) < w / max(r.wsum, 1e-9)) {
        r.lightIdx   = idx;
        r.pHatStored = pHat;
    }
}
void rUpdateNoM(inout Reservoir r, int idx, float w, float pHat, inout uint rng) {
    r.wsum += w;
    if (frand(rng) < w / max(r.wsum, 1e-9)) {
        r.lightIdx   = idx;
        r.pHatStored = pHat;
    }
}

Reservoir readResAt(uint pixIdx, bool fromA) {
    Reservoir r;
    uint b = pixIdx * 12u;
    if (fromA) {
        r.lightIdx   = resA.d[b+0];
        r.wsum       = intBitsToFloat(resA.d[b+1]);
        r.M          = resA.d[b+2];
        r.normal     = vec3(intBitsToFloat(resA.d[b+4]),
                            intBitsToFloat(resA.d[b+5]),
                            intBitsToFloat(resA.d[b+6]));
        r.depth      = intBitsToFloat(resA.d[b+7]);
        r.hitWorld   = vec3(intBitsToFloat(resA.d[b+8]),
                            intBitsToFloat(resA.d[b+9]),
                            intBitsToFloat(resA.d[b+10]));
        r.pHatStored = intBitsToFloat(resA.d[b+11]);
    } else {
        r.lightIdx   = resB.d[b+0];
        r.wsum       = intBitsToFloat(resB.d[b+1]);
        r.M          = resB.d[b+2];
        r.normal     = vec3(intBitsToFloat(resB.d[b+4]),
                            intBitsToFloat(resB.d[b+5]),
                            intBitsToFloat(resB.d[b+6]));
        r.depth      = intBitsToFloat(resB.d[b+7]);
        r.hitWorld   = vec3(intBitsToFloat(resB.d[b+8]),
                            intBitsToFloat(resB.d[b+9]),
                            intBitsToFloat(resB.d[b+10]));
        r.pHatStored = intBitsToFloat(resB.d[b+11]);
    }
    return r;
}
void writeResAt(uint pixIdx, Reservoir r, bool toA) {
    uint b = pixIdx * 12u;
    if (toA) {
        resA.d[b+0]  = r.lightIdx;
        resA.d[b+1]  = floatBitsToInt(r.wsum);
        resA.d[b+2]  = r.M;
        resA.d[b+4]  = floatBitsToInt(r.normal.x);
        resA.d[b+5]  = floatBitsToInt(r.normal.y);
        resA.d[b+6]  = floatBitsToInt(r.normal.z);
        resA.d[b+7]  = floatBitsToInt(r.depth);
        resA.d[b+8]  = floatBitsToInt(r.hitWorld.x);
        resA.d[b+9]  = floatBitsToInt(r.hitWorld.y);
        resA.d[b+10] = floatBitsToInt(r.hitWorld.z);
        resA.d[b+11] = floatBitsToInt(r.pHatStored);
    } else {
        resB.d[b+0]  = r.lightIdx;
        resB.d[b+1]  = floatBitsToInt(r.wsum);
        resB.d[b+2]  = r.M;
        resB.d[b+4]  = floatBitsToInt(r.normal.x);
        resB.d[b+5]  = floatBitsToInt(r.normal.y);
        resB.d[b+6]  = floatBitsToInt(r.normal.z);
        resB.d[b+7]  = floatBitsToInt(r.depth);
        resB.d[b+8]  = floatBitsToInt(r.hitWorld.x);
        resB.d[b+9]  = floatBitsToInt(r.hitWorld.y);
        resB.d[b+10] = floatBitsToInt(r.hitWorld.z);
        resB.d[b+11] = floatBitsToInt(r.pHatStored);
    }
}

// pHat including visibility (Bitterli Alg. 3). Inline rayQuery is much
// cheaper than traceRayEXT here because we fire ~13 shadow rays per pixel.
// (8 candidates + 1 temporal + 4 spatial)
float pHatVisible(int idx, vec3 hitPos, vec3 N) {
    if (idx < 0) return 0.0;
    vec3  lp        = lbuf.d[idx*2 + 0].xyz;
    float intensity = lbuf.d[idx*2 + 0].w;
    vec3  toL = lp - hitPos;
    float d   = length(toL);
    if (d < 1e-4 || intensity <= 0.0) return 0.0;
    vec3  L   = toL / d;
    float NdL = max(dot(N, L), 0.0);
    if (NdL <= 0.0) return 0.0;

    rayQueryEXT q;
    rayQueryInitializeEXT(q, topLevelAS,
        gl_RayFlagsTerminateOnFirstHitEXT |
        gl_RayFlagsOpaqueEXT |
        gl_RayFlagsSkipClosestHitShaderEXT,
        0xFF,
        hitPos + N * 0.001, 0.0, L, d - 0.01);
    while (rayQueryProceedEXT(q)) { }
    if (rayQueryGetIntersectionTypeEXT(q, true)
        != gl_RayQueryCommittedIntersectionNoneEXT) {
        return 0.0;
    }
    return NdL * intensity / (d * d);
}

// Cosine-weighted direction around n (pdf = cos / pi).
vec3 cosineHemisphere(vec3 n, inout uint rng) {
    float u1 = frand(rng), u2 = frand(rng);
    float r = sqrt(u1), phi = 6.28318531 * u2;
    vec3 t = normalize(abs(n.z) < 0.999 ? cross(n, vec3(0, 0, 1)) : cross(n, vec3(1, 0, 0)));
    vec3 b = cross(n, t);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

// One bounce from the visible point. Returns false on a miss (sky).
// xs / ns: hit position and geometric normal facing the ray.
bool traceBounce(vec3 origin, vec3 dir, out vec3 xs, out vec3 ns, out vec3 albedoS) {
    xs = vec3(0); ns = vec3(0); albedoS = vec3(0);
    rayQueryEXT q;
    rayQueryInitializeEXT(q, topLevelAS, gl_RayFlagsOpaqueEXT, 0xFF,
                          origin, 0.0, dir, 10000.0);
    while (rayQueryProceedEXT(q)) { }
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return false;

    uint  prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(q, true));
    float t    = rayQueryGetIntersectionTEXT(q, true);
    mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(q, true);
    vec3 p0 = fetchVert(ibuf.i[prim*3+0]);
    vec3 p1 = fetchVert(ibuf.i[prim*3+1]);
    vec3 p2 = fetchVert(ibuf.i[prim*3+2]);
    ns = normalize(mat3(o2w) * cross(p1 - p0, p2 - p0));
    if (dot(ns, dir) > 0.0) ns = -ns;
    xs = origin + dir * t;

    // matbuf colors are per-material debug hashes, so albedo comes from the
    // diffuse texture at a coarse mip; untextured materials get mid gray.
    int slot = matslot.s[trimat.m[prim]];
    if (slot >= 0) {
        vec2 bc = rayQueryGetIntersectionBarycentricsEXT(q, true);
        vec2 uv = fetchUV(uvidx.i[prim*3+0]) * (1.0 - bc.x - bc.y)
                + fetchUV(uvidx.i[prim*3+1]) * bc.x
                + fetchUV(uvidx.i[prim*3+2]) * bc.y;
        albedoS = textureLod(textures[nonuniformEXT(slot)], uv, 5.0).rgb;
    } else {
        albedoS = vec3(0.5);
    }
    return true;
}

// Same hemisphere term the DI path uses as its ambient stand-in; here it is
// the sky radiance seen along a bounce that misses.
vec3 skyRadiance(vec3 dir) {
    const vec3 skyColor    = vec3(0.50, 0.65, 0.85);
    const vec3 groundColor = vec3(0.30, 0.25, 0.22);
    return mix(groundColor, skyColor, clamp(dir.z * 0.5 + 0.5, 0.0, 1.0)) * 0.15;
}

// Outgoing radiance at the bounce hit toward the visible point: one random
// light with a shadow ray (NEE), plus the sky term as a stand-in for further
// bounces. Same units as the DI path (albedo * I * cos / d^2).
vec3 shadeBouncePoint(vec3 xs, vec3 ns, vec3 albedoS, uint numLights, inout uint rng) {
    vec3 E = skyRadiance(ns);
    int  idx = clamp(int(frand(rng) * float(numLights)), 0, int(numLights) - 1);
    vec3  lp        = lbuf.d[idx*2 + 0].xyz;
    float intensity = lbuf.d[idx*2 + 0].w;
    vec3  lcol      = lbuf.d[idx*2 + 1].rgb;
    vec3  toL = lp - xs;
    float d   = length(toL);
    vec3  L   = toL / max(d, 1e-6);
    float cosS = dot(ns, L);
    if (cosS > 0.0 && d > 1e-4) {
        rayQueryEXT q;
        rayQueryInitializeEXT(q, topLevelAS,
            gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT,
            0xFF, xs + ns * 0.001, 0.0, L, d - 0.01);
        while (rayQueryProceedEXT(q)) { }
        if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT)
            E += intensity * lcol * cosS / (d * d) * float(numLights);
    }
    return albedoS * E;
}

// Reference version of shadeBouncePoint: every light with its own shadow ray.
vec3 shadeBouncePointAll(vec3 xs, vec3 ns, vec3 albedoS, uint numLights) {
    vec3 E = skyRadiance(ns);
    for (uint i = 0u; i < numLights; ++i)
        E += pHatVisible(int(i), xs, ns) * lbuf.d[i*2u + 1u].rgb;
    return albedoS * E;
}

float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

struct GIReservoir {
    vec3  xs;          // bounce sample point
    float wsum;
    vec3  ns;          // its normal
    int   M;
    vec3  Lo;          // its outgoing radiance toward the visible point
    float pHatStored;
};

GIReservoir readGIResAt(uint pixIdx, bool fromA) {
    GIReservoir r;
    uint b = pixIdx * 12u;
    int v[12];
    for (int k = 0; k < 12; ++k) v[k] = fromA ? giResA.d[b + uint(k)] : giResB.d[b + uint(k)];
    r.xs         = vec3(intBitsToFloat(v[0]), intBitsToFloat(v[1]), intBitsToFloat(v[2]));
    r.wsum       = intBitsToFloat(v[3]);
    r.ns         = vec3(intBitsToFloat(v[4]), intBitsToFloat(v[5]), intBitsToFloat(v[6]));
    r.M          = v[7];
    r.Lo         = vec3(intBitsToFloat(v[8]), intBitsToFloat(v[9]), intBitsToFloat(v[10]));
    r.pHatStored = intBitsToFloat(v[11]);
    return r;
}
void writeGIResAt(uint pixIdx, GIReservoir r, bool toA) {
    uint b = pixIdx * 12u;
    int v[12] = int[12](
        floatBitsToInt(r.xs.x), floatBitsToInt(r.xs.y), floatBitsToInt(r.xs.z), floatBitsToInt(r.wsum),
        floatBitsToInt(r.ns.x), floatBitsToInt(r.ns.y), floatBitsToInt(r.ns.z), r.M,
        floatBitsToInt(r.Lo.x), floatBitsToInt(r.Lo.y), floatBitsToInt(r.Lo.z), floatBitsToInt(r.pHatStored));
    for (int k = 0; k < 12; ++k) {
        if (toA) giResA.d[b + uint(k)] = v[k];
        else     giResB.d[b + uint(k)] = v[k];
    }
}

// Merge reservoir c into r. pHatCurr = c's sample evaluated at the current
// pixel; jac = solid-angle Jacobian from c's visible point to ours (1 for
// the same pixel). Weight = pHatCurr * jac * W_c * M_c.
void giMerge(inout GIReservoir r, GIReservoir c, float pHatCurr, float jac, inout uint rng) {
    int M = r.M + c.M;
    if (pHatCurr > 0.0 && c.pHatStored > 0.0) {
        float w = c.wsum * pHatCurr * jac / c.pHatStored;
        r.wsum += w;
        if (frand(rng) * r.wsum < w) {
            r.xs = c.xs; r.ns = c.ns; r.Lo = c.Lo;
            r.pHatStored = pHatCurr;
        }
    }
    r.M = M;
}

bool similarSurface(vec3 nA, float dA, vec3 nB, float dB) {
    return dot(nA, nB) > 0.99
        && abs(dA - dB) <= max(dA, dB) * 0.01;
}

void main()
{
    const uint primId = uint(gl_PrimitiveID);
    const uint i0 = ibuf.i[primId*3+0];
    const uint i1 = ibuf.i[primId*3+1];
    const uint i2 = ibuf.i[primId*3+2];

    const vec3 p0 = fetchVert(i0);
    const vec3 p1 = fetchVert(i1);
    const vec3 p2 = fetchVert(i2);
    const vec2 uv0 = fetchUV(uvidx.i[primId*3+0]);
    const vec2 uv1 = fetchUV(uvidx.i[primId*3+1]);
    const vec2 uv2 = fetchUV(uvidx.i[primId*3+2]);

    vec3 normalObj = normalize(cross(p1 - p0, p2 - p0));

    const vec3 e1 = p1 - p0;
    const vec3 e2 = p2 - p0;
    const vec2 d1 = uv1 - uv0;
    const vec2 d2 = uv2 - uv0;
    const float det = d1.x * d2.y - d2.x * d1.y;
    const float invDet = (abs(det) > 1e-8) ? (1.0 / det) : 0.0;
    vec3 tangentObj   = normalize((e1 * d2.y - e2 * d1.y) * invDet);
    vec3 bitangentObj = normalize((e2 * d1.x - e1 * d2.x) * invDet);

    const mat3 objToWorld3 = mat3(gl_ObjectToWorldEXT);
    vec3 N = normalize(objToWorld3 * normalObj);
    vec3 T = normalize(objToWorld3 * tangentObj);
    vec3 B = normalize(objToWorld3 * bitangentObj);
    if (dot(N, gl_WorldRayDirectionEXT) > 0.0) { N = -N; T = -T; B = -B; }

    const vec3  hitWorld = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    const float hitDepth = gl_HitTEXT;
    const float bw = 1.0 - attribs.x - attribs.y;
    const vec2  uv = uv0*bw + uv1*attribs.x + uv2*attribs.y;

    const uint matId    = trimat.m[primId];
    const int  diffSlot = matslot.s[matId];
    const int  normSlot = matnslot.s[matId];

    // RT has no auto-derivative; pick mip from hit distance.
    const float texLod = clamp(log2(gl_HitTEXT / 16.0), 0.0, 3.0);

    vec3 baseColor = (diffSlot >= 0)
                     ? textureLod(textures[nonuniformEXT(diffSlot)], uv, texLod).rgb
                     : fetchMatColor(matId);

    vec3 shadingN = N;
    if (normSlot >= 0) {
        vec3 nmap = textureLod(textures[nonuniformEXT(normSlot)], uv, texLod).rgb * 2.0 - 1.0;
        shadingN = normalize(T * nmap.x + B * nmap.y + N * nmap.z);
    }

    const uint frameId   = floatBitsToUint(cam.misc.x) & 0x3FFFFFFFu;
    const uint numLights = floatBitsToUint(cam.misc.y) & 0x3FFFFFFFu;
    uint rng = wangHash(uint(gl_LaunchIDEXT.x) * 1973u
                      + uint(gl_LaunchIDEXT.y) * 9277u
                      + frameId * 26699u);

    const uint giMode    = floatBitsToUint(cam.misc.z) & 0x3FFFFFFFu;

    // Debug views of one cosine bounce. Albedo forced to 1 so the image is
    // the raw value. 1: bounce hit normal (black = sky). 2: radiance Lo
    // arriving along the bounce.
    if (giMode == 1u || giMode == 2u) {
        vec3 wi = cosineHemisphere(shadingN, rng);
        vec3 dbg = vec3(0.0);
        if (dot(wi, N) > 0.0) {
            vec3 xs, ns, albedoS;
            bool hit = traceBounce(hitWorld + N * 0.001, wi, xs, ns, albedoS);
            if (giMode == 1u)
                dbg = hit ? ns * 0.5 + 0.5 : vec3(0.0);
            else
                dbg = hit ? shadeBouncePoint(xs, ns, albedoS, numLights, rng) : skyRadiance(wi);
        }
        imageStore(albedoImage, ivec2(gl_LaunchIDEXT.xy), vec4(1.0));
        imageStore(matIdImage,  ivec2(gl_LaunchIDEXT.xy), uvec4(matId + 1u, 0, 0, 0));
        imageStore(depthImage,  ivec2(gl_LaunchIDEXT.xy), vec4(1.0, 0, 0, 0));
        payloadColor = dbg;
        return;
    }

    // Reference for bias measurement (averaged over frames on the CPU): every
    // light with its own shadow ray, and for refMode 2 four cosine bounces
    // each shaded by every light. Leaves the reservoirs alone. refMode 3 is
    // the normal path without the firefly clamp (raygen).
    const uint refMode = floatBitsToUint(cam.misc.w) & 0x3FFFFFFFu;
    if (refMode == 1u || refMode == 2u) {
        vec3 direct = vec3(0.0);
        for (uint i = 0u; i < numLights; ++i)
            direct += pHatVisible(int(i), hitWorld, shadingN) * lbuf.d[i*2u + 1u].rgb;
        vec3 ind = vec3(0.0);
        if (refMode == 2u) {
            const int kRefBounces = 4;
            for (int s = 0; s < kRefBounces; ++s) {
                vec3 wi = cosineHemisphere(shadingN, rng);
                if (dot(wi, N) <= 0.0) continue;
                vec3 xs, ns, albedoS;
                ind += traceBounce(hitWorld + N * 0.001, wi, xs, ns, albedoS)
                       ? shadeBouncePointAll(xs, ns, albedoS, numLights) : skyRadiance(wi);
            }
            ind /= float(kRefBounces);
        } else {
            ind = skyRadiance(shadingN);
        }
        imageStore(albedoImage, ivec2(gl_LaunchIDEXT.xy), vec4(baseColor, 1.0));
        imageStore(matIdImage,  ivec2(gl_LaunchIDEXT.xy), uvec4(matId + 1u, 0, 0, 0));
        imageStore(depthImage,  ivec2(gl_LaunchIDEXT.xy), vec4(1.0, 0, 0, 0));
        payloadColor = direct + ind;
        return;
    }

    const bool readA = (frameId & 1u) == 0u;

    Reservoir r;
    r.lightIdx   = -1;
    r.wsum       = 0.0;
    r.M          = 0;
    r.normal     = N;
    r.depth      = hitDepth;
    r.hitWorld   = hitWorld;
    r.pHatStored = 0.0;

    const int kCandidateCount = 8;
    for (int s = 0; s < kCandidateCount; ++s) {
        int   idx  = clamp(int(frand(rng) * float(numLights)), 0, int(numLights) - 1);
        float pHat = pHatVisible(idx, hitWorld, shadingN);
        if (pHat > 0.0) {
            rUpdate(r, idx, pHat * float(numLights), pHat, rng);
        } else {
            r.M += 1;   // M still counts the proposal for unbiased W
        }
    }

    const int kMaxM = 12;

    // Temporal reuse — same pixel, gated by surface similarity.
    const ivec2 launchID   = ivec2(gl_LaunchIDEXT.xy);
    const ivec2 launchSize = ivec2(gl_LaunchSizeEXT.xy);
    const uint  pixIdx     = uint(launchID.y) * uint(launchSize.x) + uint(launchID.x);
    Reservoir prev = readResAt(pixIdx, readA);
    if (prev.M > kMaxM) {
        prev.wsum *= float(kMaxM) / float(prev.M);
        prev.M     = kMaxM;
    }
    if (prev.M > 0 && prev.lightIdx >= 0 && uint(prev.lightIdx) < numLights
        && similarSurface(prev.normal, prev.depth, N, hitDepth)
        && prev.pHatStored > 0.0)
    {
        float pHat_curr = pHatVisible(prev.lightIdx, hitWorld, shadingN);
        if (pHat_curr > 0.0) {
            float weight = prev.wsum * (pHat_curr / prev.pHatStored);
            int   origM  = r.M;
            rUpdateNoM(r, prev.lightIdx, weight, pHat_curr, rng);
            r.M = origM + prev.M;
        }
    }

    // Spatial reuse — concentric-disk taps.
    const int   kSpatialTaps   = 4;
    const float kSpatialRadius = 10.0;
    for (int t = 0; t < kSpatialTaps; ++t) {
        vec2 u = vec2(frand(rng), frand(rng)) * 2.0 - 1.0;
        vec2 disk;
        if (u.x == 0.0 && u.y == 0.0) {
            disk = vec2(0.0);
        } else {
            float r2, theta;
            if (abs(u.x) > abs(u.y)) {
                r2 = u.x;
                theta = (3.14159265 / 4.0) * (u.y / u.x);
            } else {
                r2 = u.y;
                theta = 3.14159265 / 2.0 - (3.14159265 / 4.0) * (u.x / u.y);
            }
            disk = r2 * vec2(cos(theta), sin(theta));
        }
        ivec2 nl = launchID + ivec2(disk * kSpatialRadius);
        if (nl == launchID) continue;
        if (nl.x < 0 || nl.y < 0 || nl.x >= launchSize.x || nl.y >= launchSize.y) continue;
        uint nPixIdx = uint(nl.y) * uint(launchSize.x) + uint(nl.x);

        Reservoir nr = readResAt(nPixIdx, readA);
        if (nr.M > kMaxM) {
            nr.wsum *= float(kMaxM) / float(nr.M);
            nr.M     = kMaxM;
        }
        if (nr.M <= 0 || nr.lightIdx < 0 || uint(nr.lightIdx) >= numLights) continue;
        if (!similarSurface(nr.normal, nr.depth, N, hitDepth)) continue;
        if (nr.pHatStored <= 0.0) continue;

        float pHat_curr = pHatVisible(nr.lightIdx, hitWorld, shadingN);
        if (pHat_curr <= 0.0) continue;

        float weight = nr.wsum * (pHat_curr / nr.pHatStored);
        int origM = r.M;
        rUpdateNoM(r, nr.lightIdx, weight, pHat_curr, rng);
        r.M = origM + nr.M;
    }

    // Chosen sample is guaranteed visible (visibility is in pHat), so no
    // separate final shadow ray.
    vec3 lightContrib = vec3(0.0);
    if (r.lightIdx >= 0 && r.M > 0 && r.pHatStored > 0.0) {
        int   idx       = r.lightIdx;
        vec3  lp        = lbuf.d[idx*2 + 0].xyz;
        float intensity = lbuf.d[idx*2 + 0].w;
        vec3  lcol      = lbuf.d[idx*2 + 1].rgb;
        vec3  toL = lp - hitWorld;
        float d   = length(toL);
        vec3  L   = toL / max(d, 1e-6);
        float NdL = max(dot(shadingN, L), 0.0);

        float W = r.wsum / (float(r.M) * r.pHatStored);
        lightContrib = NdL * intensity * lcol / (d * d) * W;
    }

    r.normal   = N;
    r.depth    = hitDepth;
    r.hitWorld = hitWorld;
    writeResAt(pixIdx, r, !readA);

    vec3 indirect;
    if (giMode >= 3u) {
        // ReSTIR GI. Initial sample: one cosine bounce (source pdf cos/pi),
        // target pHat = lum(Lo) * cos. Mode 4 adds same-pixel temporal reuse,
        // mode 5 spatial reuse on top.
        // Albedo-demodulated like everything here: indirect = Lo * cos * W / pi.
        GIReservoir g;
        g.xs = hitWorld; g.ns = N; g.Lo = vec3(0.0);
        g.wsum = 0.0; g.M = 1; g.pHatStored = 0.0;

        vec3  wi   = cosineHemisphere(shadingN, rng);
        float cosV = dot(shadingN, wi);
        if (cosV > 0.0 && dot(wi, N) > 0.0) {
            vec3 xs, ns, albedoS;
            if (traceBounce(hitWorld + N * 0.001, wi, xs, ns, albedoS)) {
                g.xs = xs; g.ns = ns;
                g.Lo = shadeBouncePoint(xs, ns, albedoS, numLights, rng);
            } else {
                g.xs = hitWorld + wi * 1e4; g.ns = -wi;   // sky: far point
                g.Lo = skyRadiance(wi);
            }
            float pHat = luminance(g.Lo) * cosV;
            if (pHat > 0.0) {
                g.wsum       = pHat / (cosV / 3.14159265);
                g.pHatStored = pHat;
            }
        }

        if (giMode >= 4u) {
            // Same pixel, gated on the DI reservoir's last-frame surface.
            const int kGIMaxM = 10;
            GIReservoir gp = readGIResAt(pixIdx, readA);
            if (gp.M > kGIMaxM) {
                gp.wsum *= float(kGIMaxM) / float(gp.M);
                gp.M     = kGIMaxM;
            }
            if (gp.M > 0 && similarSurface(prev.normal, prev.depth, N, hitDepth)) {
                float c = max(dot(shadingN, normalize(gp.xs - hitWorld)), 0.0);
                giMerge(g, gp, luminance(gp.Lo) * c, 1.0, rng);
            }
        }

        // Stored before spatial reuse (as in Ouyang et al.): writing the
        // spatial result back lets it feed the next frame's taps, and with
        // Jacobians up to 100 that loop can run away.
        writeGIResAt(pixIdx, g, !readA);

        if (giMode >= 5u) {
            // Spatial: neighbors' last-frame reservoirs. Each reused sample is
            // re-checked for visibility from our point, and reweighted by the
            // Jacobian (cos_ours / cos_theirs) * (d_theirs^2 / d_ours^2) at xs.
            const int   kGITaps   = 3;
            const float kGIRadius = 8.0;
            const int   kGIMaxMs  = 10;
            for (int t = 0; t < kGITaps; ++t) {
                float a  = 6.28318531 * frand(rng);
                float rr = kGIRadius * sqrt(frand(rng));
                ivec2 nl = launchID + ivec2(vec2(cos(a), sin(a)) * rr);
                if (nl == launchID) continue;
                if (nl.x < 0 || nl.y < 0 || nl.x >= launchSize.x || nl.y >= launchSize.y) continue;
                uint nPix = uint(nl.y) * uint(launchSize.x) + uint(nl.x);

                Reservoir   nd = readResAt(nPix, readA);   // neighbor's surface
                if (nd.M <= 0 || !similarSurface(nd.normal, nd.depth, N, hitDepth)) continue;
                GIReservoir gn = readGIResAt(nPix, readA);
                if (gn.M <= 0 || gn.pHatStored <= 0.0) continue;
                if (gn.M > kGIMaxMs) {
                    gn.wsum *= float(kGIMaxMs) / float(gn.M);
                    gn.M     = kGIMaxMs;
                }

                vec3  toS  = gn.xs - hitWorld;
                float dC   = length(toS);
                vec3  dir  = toS / max(dC, 1e-6);
                float cosV = dot(shadingN, dir);
                if (cosV <= 0.0 || dot(dir, N) <= 0.0) continue;

                rayQueryEXT q;
                rayQueryInitializeEXT(q, topLevelAS,
                    gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT,
                    0xFF, hitWorld + N * 0.001, 0.0, dir, max(dC - 0.01, 0.0));
                while (rayQueryProceedEXT(q)) { }
                if (rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT)
                    continue;

                vec3  fromN = gn.xs - nd.hitWorld;
                float dO    = length(fromN);
                float cosC  = abs(dot(gn.ns, -dir));
                float cosO  = abs(dot(gn.ns, -fromN / max(dO, 1e-6)));
                float jac   = clamp((cosC / max(cosO, 1e-4)) * (dO * dO) / max(dC * dC, 1e-8), 0.01, 100.0);

                giMerge(g, gn, luminance(gn.Lo) * cosV, jac, rng);
            }
        }

        indirect = vec3(0.0);
        if (g.pHatStored > 0.0) {
            float W    = g.wsum / (float(g.M) * g.pHatStored);
            float cosF = max(dot(shadingN, normalize(g.xs - hitWorld)), 0.0);
            indirect = g.Lo * cosF * W / 3.14159265;
        }
    } else {
        // Hemisphere ambient as a cheap stand-in for sky / multi-bounce GI
        // when GI is off. Albedo-demodulated, raygen multiplies albedo back.
        indirect = skyRadiance(shadingN);
    }
    const vec3 finalColor = indirect + lightContrib;

    // alpha=1 = real surface (miss writes 0 for sky).
    imageStore(albedoImage, ivec2(gl_LaunchIDEXT.xy), vec4(baseColor, 1.0));
    imageStore(matIdImage,  ivec2(gl_LaunchIDEXT.xy), uvec4(matId + 1u, 0, 0, 0));
    imageStore(depthImage,  ivec2(gl_LaunchIDEXT.xy), vec4(1.0, 0, 0, 0));

    payloadColor = finalColor;
}
