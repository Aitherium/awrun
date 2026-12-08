/*
 * awzeal_microsec.c — Zero-libc freestanding security triage & rule-synthesis micro-agent
 *
 * Compiles from ONE source file with zero libc / zero dynamic links into:
 *   1) wasm32 freestanding (-ffreestanding -nostdlib --no-entry) -> Cloudflare Workers + Browser
 *   2) x86_64 static Linux ELF (-ffreestanding -nostdlib -static) -> GitHub Actions + Local Silicon
 *
 * Input protocol (stdin on ELF, linear memory buffer on WASM):
 *   Raw JSON payload of a real STIX 2.1 object, Advisory, Rulepack, or Remediation entry.
 *   Optional prefix line: "#META <agent_id> <plane>\n" followed by JSON payload.
 *
 * Output protocol (stdout on ELF, linear memory output buffer on WASM):
 *   Compact JSON verdict with:
 *     - agent_id, plane, artifact_id, artifact_type
 *     - risk_score (0..100), severity (CRITICAL|HIGH|MEDIUM|LOW)
 *     - vector (primary attack class), gate (CONTAIN_AND_DECISION_CARD|ESCALATE_TIER2_PATCH|AUTO_RULE_SYNTH|CATALOG_INDEXED)
 *     - mitre_id, cve_id, owasp_id, ioc_ip, ioc_hash_prefix
 *     - rule_engine, rule_id, rule_action (synthesized concrete defensive policy)
 *     - exec_us (ELF monotonic microseconds), proof_sha256 (FIPS-180-4 SHA-256 computed in-binary)
 *
 * Apache-2.0 — Aitherium / awrun micro-agent runtime
 */

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          i64;
typedef unsigned long      usize;

/* ---------------- Freestanding primitives (zero libc) ---------------- */

static void mem_zero(void *dst, usize n) {
    volatile u8 *p = (volatile u8 *)dst;
    for (usize i = 0; i < n; i++) p[i] = 0;
}

static void mem_copy(void *dst, const void *src, usize n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;
    for (usize i = 0; i < n; i++) d[i] = s[i];
}

static usize str_len(const char *s) {
    usize n = 0;
    while (s[n]) n++;
    return n;
}

static u8 to_lower(u8 c) {
    return (c >= 'A' && c <= 'Z') ? (u8)(c + 32) : c;
}

static int is_digit(u8 c) { return c >= '0' && c <= '9'; }
static int is_hex(u8 c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
static int is_alnum_dash(u8 c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':';
}

static int contains_ci(const u8 *buf, usize len, const char *needle) {
    usize nlen = str_len(needle);
    if (nlen == 0 || nlen > len) return 0;
    for (usize i = 0; i + nlen <= len; i++) {
        usize j = 0;
        while (j < nlen && to_lower(buf[i + j]) == to_lower((u8)needle[j])) j++;
        if (j == nlen) return 1;
    }
    return 0;
}

/* Extract JSON string field value for "key": "value" (lightweight freestanding scanner) */
static usize extract_json_str(const u8 *buf, usize len, const char *key, char *out, usize out_cap) {
    usize klen = str_len(key);
    out[0] = 0;
    for (usize i = 0; i + klen + 4 < len; i++) {
        if (buf[i] != '"') continue;
        usize j = 0;
        while (j < klen && buf[i + 1 + j] == (u8)key[j]) j++;
        if (j != klen || buf[i + 1 + klen] != '"') continue;
        usize p = i + 2 + klen;
        while (p < len && (buf[p] == ' ' || buf[p] == '\t' || buf[p] == '\r' || buf[p] == '\n')) p++;
        if (p >= len || buf[p] != ':') continue;
        p++;
        while (p < len && (buf[p] == ' ' || buf[p] == '\t' || buf[p] == '\r' || buf[p] == '\n')) p++;
        if (p >= len || buf[p] != '"') continue;
        p++;
        usize o = 0;
        while (p < len && buf[p] != '"' && o + 1 < out_cap) {
            if (buf[p] == '\\' && p + 1 < len) {
                p++;
                out[o++] = (char)buf[p++];
            } else {
                u8 ch = buf[p++];
                out[o++] = (ch >= 0x20 && ch < 0x7f) ? (char)ch : '_';
            }
        }
        out[o] = 0;
        return o;
    }
    return 0;
}

/* Extract first integer field value for "key": 85 */
static int extract_json_int(const u8 *buf, usize len, const char *key, int fallback) {
    usize klen = str_len(key);
    for (usize i = 0; i + klen + 3 < len; i++) {
        if (buf[i] != '"') continue;
        usize j = 0;
        while (j < klen && buf[i + 1 + j] == (u8)key[j]) j++;
        if (j != klen || buf[i + 1 + klen] != '"') continue;
        usize p = i + 2 + klen;
        while (p < len && (buf[p] == ' ' || buf[p] == '\t')) p++;
        if (p >= len || buf[p] != ':') continue;
        p++;
        while (p < len && (buf[p] == ' ' || buf[p] == '\t')) p++;
        if (p < len && is_digit(buf[p])) {
            int val = 0;
            while (p < len && is_digit(buf[p]) && val < 1000000) {
                val = val * 10 + (int)(buf[p++] - '0');
            }
            return val;
        }
    }
    return fallback;
}

/* Pattern extractors: MITRE T1xxx, CVE-YYYY-NNNN, OWASP ASIxx, IPv4, 64-hex SHA256 */
static void extract_mitre(const u8 *buf, usize len, char *out, usize cap) {
    out[0] = 0;
    for (usize i = 0; i + 5 <= len; i++) {
        if (buf[i] == 'T' && is_digit(buf[i+1]) && is_digit(buf[i+2]) && is_digit(buf[i+3]) && is_digit(buf[i+4])) {
            if (i > 0 && is_alnum_dash(buf[i-1]) && buf[i-1] != ':' && buf[i-1] != '-') continue;
            usize k = 5;
            if (i + 9 <= len && buf[i+5] == '.' && is_digit(buf[i+6]) && is_digit(buf[i+7]) && is_digit(buf[i+8])) k = 9;
            if (k + 1 <= cap) {
                mem_copy(out, buf + i, k);
                out[k] = 0;
                return;
            }
        }
    }
}

static void extract_cve(const u8 *buf, usize len, char *out, usize cap) {
    out[0] = 0;
    for (usize i = 0; i + 13 <= len; i++) {
        if ((buf[i] == 'C' || buf[i] == 'c') && (buf[i+1] == 'V' || buf[i+1] == 'v') &&
            (buf[i+2] == 'E' || buf[i+2] == 'e') && buf[i+3] == '-' &&
            is_digit(buf[i+4]) && is_digit(buf[i+5]) && is_digit(buf[i+6]) && is_digit(buf[i+7]) && buf[i+8] == '-') {
            usize k = 9;
            while (i + k < len && is_digit(buf[i+k]) && k < 20) k++;
            if (k >= 13 && k + 1 <= cap) {
                for (usize j = 0; j < k; j++) {
                    u8 c = buf[i + j];
                    out[j] = (j < 3 && c >= 'a' && c <= 'z') ? (char)(c - 32) : (char)c;
                }
                out[k] = 0;
                return;
            }
        }
    }
}

static void extract_owasp_asi(const u8 *buf, usize len, char *out, usize cap) {
    out[0] = 0;
    for (usize i = 0; i + 5 <= len; i++) {
        if (buf[i] == 'A' && buf[i+1] == 'S' && buf[i+2] == 'I' && is_digit(buf[i+3]) && is_digit(buf[i+4])) {
            if (6 <= cap) {
                mem_copy(out, buf + i, 5);
                out[5] = 0;
                return;
            }
        }
    }
}

static void extract_ipv4(const u8 *buf, usize len, char *out, usize cap) {
    out[0] = 0;
    for (usize i = 0; i + 7 <= len; i++) {
        if (!is_digit(buf[i])) continue;
        if (i > 0 && (is_digit(buf[i-1]) || buf[i-1] == '.')) continue;
        usize p = i;
        int octs = 0, ok = 1;
        for (int o = 0; o < 4; o++) {
            int v = 0, d = 0;
            while (p < len && is_digit(buf[p]) && d < 3) {
                v = v * 10 + (int)(buf[p++] - '0');
                d++;
            }
            if (d == 0 || v > 255) { ok = 0; break; }
            octs++;
            if (o < 3) {
                if (p >= len || buf[p] != '.') { ok = 0; break; }
                p++;
            }
        }
        if (ok && octs == 4) {
            if (p < len && (is_digit(buf[p]) || buf[p] == '.')) continue;
            usize k = p - i;
            /* skip version strings like 2.1.0.0 starting with 0. or 1.0. or 2.1. */
            if (buf[i] == '0' && buf[i+1] == '.') continue;
            if (k + 1 <= cap) {
                mem_copy(out, buf + i, k);
                out[k] = 0;
                return;
            }
        }
    }
}

static void extract_sha256_prefix(const u8 *buf, usize len, char *out, usize cap) {
    out[0] = 0;
    for (usize i = 0; i + 64 <= len; i++) {
        if (i > 0 && is_hex(buf[i-1])) continue;
        usize j = 0;
        while (j < 64 && is_hex(buf[i + j])) j++;
        if (j == 64 && (i + 64 == len || !is_hex(buf[i + 64]))) {
            usize take = cap - 1 < 16 ? cap - 1 : 16;
            for (usize k = 0; k < take; k++) out[k] = (char)to_lower(buf[i + k]);
            out[take] = 0;
            return;
        }
    }
}

/* ---------------- Freestanding FIPS-180-4 SHA-256 ---------------- */

static const u32 SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

typedef struct {
    u32 state[8];
    u64 bitlen;
    u8  data[64];
    u32 datalen;
} Sha256Ctx;

static u32 rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(Sha256Ctx *ctx, const u8 block[64]) {
    u32 w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((u32)block[i*4] << 24) | ((u32)block[i*4+1] << 16) |
               ((u32)block[i*4+2] << 8) | (u32)block[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        u32 s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        u32 s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    u32 a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    u32 e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        u32 S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        u32 ch = (e & f) ^ ((~e) & g);
        u32 t1 = h + S1 + ch + SHA256_K[i] + w[i];
        u32 S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const u8 *data, usize len) {
    for (usize i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final_hex(Sha256Ctx *ctx, char hex[65]) {
    u32 i = ctx->datalen;
    ctx->bitlen += (u64)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0;
    for (int j = 7; j >= 0; j--) {
        ctx->data[56 + (7 - j)] = (u8)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    sha256_transform(ctx, ctx->data);
    static const char HEX[] = "0123456789abcdef";
    for (int j = 0; j < 8; j++) {
        u32 v = ctx->state[j];
        hex[j*8+0] = HEX[(v >> 28) & 0xf];
        hex[j*8+1] = HEX[(v >> 24) & 0xf];
        hex[j*8+2] = HEX[(v >> 20) & 0xf];
        hex[j*8+3] = HEX[(v >> 16) & 0xf];
        hex[j*8+4] = HEX[(v >> 12) & 0xf];
        hex[j*8+5] = HEX[(v >> 8) & 0xf];
        hex[j*8+6] = HEX[(v >> 4) & 0xf];
        hex[j*8+7] = HEX[v & 0xf];
    }
    hex[64] = 0;
}

/* ---------------- JSON output builder (zero libc) ---------------- */

typedef struct {
    char *buf;
    usize len;
    usize cap;
} OutBuf;

static void ob_puts(OutBuf *o, const char *s) {
    while (*s && o->len + 1 < o->cap) o->buf[o->len++] = *s++;
    o->buf[o->len] = 0;
}

static void ob_put_json_str(OutBuf *o, const char *s) {
    ob_puts(o, "\"");
    for (; *s && o->len + 4 < o->cap; s++) {
        u8 c = (u8)*s;
        if (c == '"' || c == '\\') {
            o->buf[o->len++] = '\\';
            o->buf[o->len++] = (char)c;
        } else if (c == '\n') {
            o->buf[o->len++] = '\\'; o->buf[o->len++] = 'n';
        } else if (c == '\r' || c == '\t') {
            o->buf[o->len++] = ' ';
        } else if (c >= 0x20 && c < 0x7f) {
            o->buf[o->len++] = (char)c;
        }
    }
    ob_puts(o, "\"");
}

static void ob_put_u64(OutBuf *o, u64 v) {
    char tmp[24];
    int n = 0;
    if (v == 0) { tmp[n++] = '0'; }
    else {
        while (v > 0 && n < 23) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
    }
    while (n > 0 && o->len + 1 < o->cap) o->buf[o->len++] = tmp[--n];
    o->buf[o->len] = 0;
}

/* ---------------- Core Security Micro-Agent Triage Engine ---------------- */

static usize run_microsec_agent(
    const u8 *raw, usize raw_len,
    u64 exec_us_hint,
    char *out_buf, usize out_cap
) {
    char agent_id[64];
    char plane[32];
    char prev_mem[68];
    agent_id[0] = 0;
    plane[0] = 0;
    prev_mem[0] = 0;

    const u8 *payload = raw;
    usize payload_len = raw_len;

    /* Optional header: #META <agent_id> <plane> [prev_mem_hash]\n */
    if (raw_len > 6 && raw[0] == '#' && raw[1] == 'M' && raw[2] == 'E' &&
        raw[3] == 'T' && raw[4] == 'A' && raw[5] == ' ') {
        usize p = 6, ai = 0, pi = 0, mi = 0;
        while (p < raw_len && raw[p] != ' ' && raw[p] != '\n' && ai + 1 < sizeof(agent_id)) {
            agent_id[ai++] = (char)raw[p++];
        }
        agent_id[ai] = 0;
        if (p < raw_len && raw[p] == ' ') p++;
        while (p < raw_len && raw[p] != ' ' && raw[p] != '\n' && raw[p] != '\r' && pi + 1 < sizeof(plane)) {
            plane[pi++] = (char)raw[p++];
        }
        plane[pi] = 0;
        if (p < raw_len && raw[p] == ' ') p++;
        while (p < raw_len && raw[p] != ' ' && raw[p] != '\n' && raw[p] != '\r' && mi + 1 < sizeof(prev_mem)) {
            prev_mem[mi++] = (char)raw[p++];
        }
        prev_mem[mi] = 0;
        while (p < raw_len && raw[p] != '\n') p++;
        if (p < raw_len && raw[p] == '\n') p++;
        payload = raw + p;
        payload_len = raw_len - p;
    }

    if (!agent_id[0]) { mem_copy(agent_id, "agent-00000", 12); }
    if (!plane[0]) {
#ifdef __wasm__
        mem_copy(plane, "wasm", 5);
#else
        mem_copy(plane, "elf", 4);
#endif
    }
    if (!prev_mem[0]) { mem_copy(prev_mem, "genesis", 8); }

    char artifact_id[128];
    char artifact_type[48];
    char declared_sev[24];
    char title[128];

    if (!extract_json_str(payload, payload_len, "advisory_id", artifact_id, sizeof(artifact_id))) {
        if (!extract_json_str(payload, payload_len, "rule_id", artifact_id, sizeof(artifact_id))) {
            if (!extract_json_str(payload, payload_len, "remediation_id", artifact_id, sizeof(artifact_id))) {
                extract_json_str(payload, payload_len, "id", artifact_id, sizeof(artifact_id));
            }
        }
    }
    if (!artifact_id[0]) mem_copy(artifact_id, "unknown-artifact", 17);

    if (!extract_json_str(payload, payload_len, "type", artifact_type, sizeof(artifact_type))) {
        if (contains_ci(payload, payload_len, "\"advisory_id\"")) mem_copy(artifact_type, "advisory", 9);
        else if (contains_ci(payload, payload_len, "\"rule_id\"")) mem_copy(artifact_type, "rulepack", 9);
        else if (contains_ci(payload, payload_len, "\"remediation_id\"") || contains_ci(payload, payload_len, "\"patch")) mem_copy(artifact_type, "remediation", 12);
        else mem_copy(artifact_type, "stix-object", 12);
    }

    extract_json_str(payload, payload_len, "severity", declared_sev, sizeof(declared_sev));
    if (!extract_json_str(payload, payload_len, "title", title, sizeof(title))) {
        if (!extract_json_str(payload, payload_len, "name", title, sizeof(title))) {
            extract_json_str(payload, payload_len, "signature", title, sizeof(title));
        }
    }

    int confidence = extract_json_int(payload, payload_len, "confidence", 65);
    if (confidence > 100) confidence = 100;

    char mitre[16], cve[24], owasp[16], ioc_ip[24], ioc_hash[24];
    extract_mitre(payload, payload_len, mitre, sizeof(mitre));
    extract_cve(payload, payload_len, cve, sizeof(cve));
    extract_owasp_asi(payload, payload_len, owasp, sizeof(owasp));
    extract_ipv4(payload, payload_len, ioc_ip, sizeof(ioc_ip));
    extract_sha256_prefix(payload, payload_len, ioc_hash, sizeof(ioc_hash));

    /* Multi-vector deterministic security classification & risk scoring */
    int score = 20;
    const char *vector = "telemetry_correlation";
    const char *rule_engine = "AitherSentinel";
    const char *rule_action = "log_and_correlate";

    if (contains_ci(payload, payload_len, "prompt injection") ||
        contains_ci(payload, payload_len, "tool_poison") ||
        contains_ci(payload, payload_len, "ignore_system_prompt") ||
        contains_ci(payload, payload_len, "mcp_agent_gateway")) {
        score += 55;
        vector = "mcp_prompt_injection";
        rule_engine = "AitherGuard";
        rule_action = "block_tool_hijack_and_quarantine_session";
    } else if (contains_ci(payload, payload_len, "container escape") ||
               contains_ci(payload, payload_len, "docker engine") ||
               contains_ci(payload, payload_len, "privileged") ||
               contains_ci(payload, payload_len, "runc")) {
        score += 54;
        vector = "container_escape";
        rule_engine = "AitherFirewall";
        rule_action = "drop_docker_api_and_isolate_workload";
    } else if (contains_ci(payload, payload_len, "credential") ||
               contains_ci(payload, payload_len, "exfiltrat") ||
               contains_ci(payload, payload_len, "secret") ||
               contains_ci(payload, payload_len, "read_env") ||
               contains_ci(payload, payload_len, "token")) {
        score += 50;
        vector = "credential_exfil";
        rule_engine = "AitherGuard";
        rule_action = "revoke_token_and_enforce_awwall_egress";
    } else if (contains_ci(payload, payload_len, "remote code") ||
               contains_ci(payload, payload_len, "command and scripting") ||
               contains_ci(payload, payload_len, "rce") ||
               contains_ci(payload, payload_len, "shell") ||
               contains_ci(payload, payload_len, "T1059")) {
        score += 48;
        vector = "rce_cmd_exec";
        rule_engine = "Sigma";
        rule_action = "terminate_proc_tree_and_patch_entrypoint";
    } else if (contains_ci(payload, payload_len, "cryptominer") ||
               contains_ci(payload, payload_len, "dropper") ||
               contains_ci(payload, payload_len, "malware") ||
               contains_ci(payload, payload_len, "ransom")) {
        score += 46;
        vector = "malware_dropper";
        rule_engine = "YARA";
        rule_action = "quarantine_hash_and_block_c2_egress";
    } else if (contains_ci(payload, payload_len, "ssrf") ||
               contains_ci(payload, payload_len, "169.254.169.254") ||
               contains_ci(payload, payload_len, "metadata") ||
               contains_ci(payload, payload_len, "egress")) {
        score += 44;
        vector = "ssrf_egress_bypass";
        rule_engine = "AitherFirewall";
        rule_action = "deny_imds_and_lock_awwall_allowlist";
    } else if (contains_ci(payload, payload_len, "supply") ||
               contains_ci(payload, payload_len, "typosquat") ||
               contains_ci(payload, payload_len, "dependency") ||
               contains_ci(payload, payload_len, "npm") ||
               contains_ci(payload, payload_len, "pypi")) {
        score += 42;
        vector = "supply_chain_poison";
        rule_engine = "AitherGuard";
        rule_action = "pin_awseal_digest_and_block_package";
    } else if (contains_ci(payload, payload_len, "auth") ||
               contains_ci(payload, payload_len, "bypass") ||
               contains_ci(payload, payload_len, "jwt") ||
               contains_ci(payload, payload_len, "oidc")) {
        score += 44;
        vector = "auth_bypass";
        rule_engine = "AitherGuard";
        rule_action = "enforce_zeroauthy_mfa_and_rotate_keys";
    } else if (contains_ci(payload, payload_len, "\"hashes\"") || ioc_hash[0]) {
        score += 35;
        vector = "ioc_file_hash";
        rule_engine = "YARA";
        rule_action = "denylist_sha256_in_awnix_ima";
    } else if (contains_ci(payload, payload_len, "\"indicator\"")) {
        score += 38;
        vector = "active_ioc_indicator";
        rule_engine = "Sigma";
        rule_action = "deploy_sigma_sensor_rule";
    } else if (contains_ci(payload, payload_len, "observed-data") ||
               contains_ci(payload, payload_len, "high_signal_exploit")) {
        score += 36;
        vector = "exploit_telemetry";
        rule_engine = "AitherSentinel";
        rule_action = "correlate_sensor_and_rate_limit";
    } else if (contains_ci(payload, payload_len, "\"relationship\"")) {
        score += 18;
        vector = "stix_graph_edge";
        rule_engine = "AitherSentinel";
        rule_action = "link_threat_graph_entity";
    }

    /* Severity & IOC enrichment bonuses */
    if (contains_ci((const u8 *)declared_sev, str_len(declared_sev), "critical")) score += 20;
    else if (contains_ci((const u8 *)declared_sev, str_len(declared_sev), "high")) score += 12;
    else if (contains_ci((const u8 *)declared_sev, str_len(declared_sev), "medium")) score += 5;

    if (contains_ci(payload, payload_len, "x-aither-agentic-pattern")) score += 15;
    if (contains_ci(payload, payload_len, "high_signal_exploit")) score += 10;
    if (cve[0]) score += 8;
    if (mitre[0]) score += 5;
    if (owasp[0]) score += 7;
    if (ioc_ip[0]) score += 4;
    if (confidence >= 85) score += 6;
    if (score > 100) score = 100;

    const char *severity = "LOW";
    const char *gate = "CATALOG_INDEXED";
    if (score >= 85) {
        severity = "CRITICAL";
        gate = "CONTAIN_AND_DECISION_CARD";
    } else if (score >= 70) {
        severity = "HIGH";
        gate = "ESCALATE_TIER2_PATCH";
    } else if (score >= 45) {
        severity = "MEDIUM";
        gate = "AUTO_RULE_SYNTH";
    }

    /* Compute FIPS-180-4 SHA-256 execution proof inside the zero-libc binary */
    Sha256Ctx sha;
    sha256_init(&sha);
    sha256_update(&sha, (const u8 *)agent_id, str_len(agent_id));
    sha256_update(&sha, (const u8 *)"|", 1);
    sha256_update(&sha, (const u8 *)plane, str_len(plane));
    sha256_update(&sha, (const u8 *)"|", 1);
    sha256_update(&sha, (const u8 *)artifact_id, str_len(artifact_id));
    sha256_update(&sha, (const u8 *)"|", 1);
    sha256_update(&sha, (const u8 *)severity, str_len(severity));
    sha256_update(&sha, (const u8 *)"|", 1);
    sha256_update(&sha, (const u8 *)vector, str_len(vector));
    sha256_update(&sha, (const u8 *)"|", 1);
    sha256_update(&sha, payload, payload_len);
    char proof_hex[65];
    sha256_final_hex(&sha, proof_hex);

    /* Persistent AitherIdentity DID + chained awm memory digest */
    char did[96];
    OutBuf dob = { did, 0, sizeof(did) };
    ob_puts(&dob, "did:aither:microsec:");
    ob_puts(&dob, agent_id);

    Sha256Ctx msha;
    sha256_init(&msha);
    sha256_update(&msha, (const u8 *)did, str_len(did));
    sha256_update(&msha, (const u8 *)"|", 1);
    sha256_update(&msha, (const u8 *)prev_mem, str_len(prev_mem));
    sha256_update(&msha, (const u8 *)"|", 1);
    sha256_update(&msha, (const u8 *)proof_hex, 64);
    char mem_hex[65];
    sha256_final_hex(&msha, mem_hex);

    /* Emit compact JSON verdict */
    OutBuf o = { out_buf, 0, out_cap };
    ob_puts(&o, "{\"agent_id\":");        ob_put_json_str(&o, agent_id);
    ob_puts(&o, ",\"did\":");             ob_put_json_str(&o, did);
    ob_puts(&o, ",\"plane\":");           ob_put_json_str(&o, plane);
    ob_puts(&o, ",\"artifact_id\":");     ob_put_json_str(&o, artifact_id);
    ob_puts(&o, ",\"artifact_type\":");   ob_put_json_str(&o, artifact_type);
    ob_puts(&o, ",\"risk_score\":");      ob_put_u64(&o, (u64)score);
    ob_puts(&o, ",\"severity\":");        ob_put_json_str(&o, severity);
    ob_puts(&o, ",\"vector\":");          ob_put_json_str(&o, vector);
    ob_puts(&o, ",\"gate\":");            ob_put_json_str(&o, gate);
    ob_puts(&o, ",\"mitre\":");           ob_put_json_str(&o, mitre);
    ob_puts(&o, ",\"cve\":");             ob_put_json_str(&o, cve);
    ob_puts(&o, ",\"owasp\":");           ob_put_json_str(&o, owasp);
    ob_puts(&o, ",\"ioc_ip\":");          ob_put_json_str(&o, ioc_ip);
    ob_puts(&o, ",\"ioc_hash\":");        ob_put_json_str(&o, ioc_hash);
    ob_puts(&o, ",\"rule_engine\":");     ob_put_json_str(&o, rule_engine);
    ob_puts(&o, ",\"rule_action\":");     ob_put_json_str(&o, rule_action);
    ob_puts(&o, ",\"input_bytes\":");     ob_put_u64(&o, (u64)payload_len);
    ob_puts(&o, ",\"exec_us\":");         ob_put_u64(&o, exec_us_hint);
    ob_puts(&o, ",\"proof_sha256\":");    ob_put_json_str(&o, proof_hex);
    ob_puts(&o, ",\"mem_chain_sha256\":"); ob_put_json_str(&o, mem_hex);
    ob_puts(&o, "}\n");
    return o.len;
}

/* ---------------- Target A: Freestanding WASM32 exports ---------------- */
#ifdef __wasm__

#define WASM_IN_CAP  (64 * 1024)
#define WASM_OUT_CAP (4 * 1024)

static u8   g_wasm_in[WASM_IN_CAP];
static char g_wasm_out[WASM_OUT_CAP];
static u32  g_wasm_out_len = 0;

__attribute__((export_name("get_in_ptr")))
u32 get_in_ptr(void) { return (u32)(usize)g_wasm_in; }

__attribute__((export_name("get_in_cap")))
u32 get_in_cap(void) { return WASM_IN_CAP; }

__attribute__((export_name("get_out_ptr")))
u32 get_out_ptr(void) { return (u32)(usize)g_wasm_out; }

__attribute__((export_name("get_out_len")))
u32 get_out_len(void) { return g_wasm_out_len; }

__attribute__((export_name("triage_run")))
u32 triage_run(u32 in_len) {
    if (in_len > WASM_IN_CAP) in_len = WASM_IN_CAP;
    g_wasm_out_len = (u32)run_microsec_agent(g_wasm_in, (usize)in_len, 0, g_wasm_out, WASM_OUT_CAP);
    return g_wasm_out_len;
}

/* ---------------- Target B: Zero-libc Linux x86_64 static ELF ---------------- */
#else

struct timespec_raw {
    i64 tv_sec;
    i64 tv_nsec;
};

static i64 sys_read(int fd, void *buf, usize count) {
    i64 ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(0), "D"(fd), "S"(buf), "d"(count) : "rcx", "r11", "memory");
    return ret;
}

static i64 sys_write(int fd, const void *buf, usize count) {
    i64 ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(1), "D"(fd), "S"(buf), "d"(count) : "rcx", "r11", "memory");
    return ret;
}

static i64 sys_clock_gettime(int clk_id, struct timespec_raw *ts) {
    i64 ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(228), "D"(clk_id), "S"(ts) : "rcx", "r11", "memory");
    return ret;
}

static __attribute__((noreturn)) void sys_exit(int code) {
    __asm__ volatile("syscall" :: "a"(60), "D"(code) : "rcx", "r11");
    __builtin_unreachable();
}

static u64 now_us(void) {
    struct timespec_raw ts;
    ts.tv_sec = 0; ts.tv_nsec = 0;
    sys_clock_gettime(1 /* CLOCK_MONOTONIC */, &ts);
    return (u64)ts.tv_sec * 1000000ULL + (u64)(ts.tv_nsec / 1000LL);
}

#define ELF_IN_CAP  (256 * 1024)
#define ELF_OUT_CAP (4 * 1024)
static u8   g_elf_in[ELF_IN_CAP];
static char g_elf_out[ELF_OUT_CAP];

static __attribute__((noinline, noreturn)) void elf_main(void) {
    u64 t0 = now_us();
    usize total = 0;
    while (total < ELF_IN_CAP) {
        i64 n = sys_read(0, g_elf_in + total, ELF_IN_CAP - total);
        if (n <= 0) break;
        total += (usize)n;
    }
    u64 t1 = now_us();
    u64 elapsed = (t1 >= t0) ? (t1 - t0) : 0;
    usize out_len = run_microsec_agent(g_elf_in, total, elapsed, g_elf_out, ELF_OUT_CAP);
    u64 t2 = now_us();
    if (t2 > t0 && out_len > 0 && elapsed == 0) {
        out_len = run_microsec_agent(g_elf_in, total, t2 - t0, g_elf_out, ELF_OUT_CAP);
    }
    usize written = 0;
    while (written < out_len) {
        i64 w = sys_write(1, g_elf_out + written, out_len - written);
        if (w <= 0) break;
        written += (usize)w;
    }
    sys_exit(0);
}

__attribute__((naked)) void _start(void) {
    __asm__ volatile(
        "xor %%rbp, %%rbp\n"
        "and $-16, %%rsp\n"
        "call %P0\n"
        :: "i"(elf_main)
    );
}
#endif
