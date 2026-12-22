// Minimal self-contained JSON parser/serializer for xxq (no external deps).
#pragma once
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace xxq {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool b = false;
    bool is_int = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    Json() = default;
    explicit Json(std::nullptr_t) : type(Type::Null) {}
    Json(bool v) : type(Type::Bool), b(v) {}
    Json(int v) : type(Type::Number), is_int(true), i(v), d(v) {}
    Json(int64_t v) : type(Type::Number), is_int(true), i(v), d((double)v) {}
    Json(uint64_t v) : type(Type::Number), is_int(true), i((int64_t)v), d((double)v) {}
    Json(double v) : type(Type::Number), is_int(false), d(v) {}
    Json(const char* v) : type(Type::String), s(v) {}
    Json(std::string v) : type(Type::String), s(std::move(v)) {}
    static Json array() { Json j; j.type = Type::Array; return j; }
    static Json object() { Json j; j.type = Type::Object; return j; }

    bool is_null() const { return type == Type::Null; }
    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Number; }
    bool is_bool() const { return type == Type::Bool; }

    // Object access
    bool contains(const std::string& k) const { return type == Type::Object && obj.find(k) != obj.end(); }
    const Json& at(const std::string& k) const {
        if (type != Type::Object) throw std::runtime_error("json: not an object while accessing '" + k + "'");
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("json: missing key '" + k + "'");
        return it->second;
    }
    Json& operator[](const std::string& k) {
        if (type == Type::Null) type = Type::Object;
        if (type != Type::Object) throw std::runtime_error("json: not an object");
        return obj[k];
    }
    // Array access
    const Json& at(size_t idx) const {
        if (type != Type::Array) throw std::runtime_error("json: not an array");
        return arr.at(idx);
    }
    size_t size() const {
        if (type == Type::Array) return arr.size();
        if (type == Type::Object) return obj.size();
        return 0;
    }
    void push(Json v) {
        if (type == Type::Null) type = Type::Array;
        if (type != Type::Array) throw std::runtime_error("json: not an array");
        arr.push_back(std::move(v));
    }

    int64_t as_int() const {
        if (type != Type::Number) throw std::runtime_error("json: not a number");
        return is_int ? i : (int64_t)std::llround(d);
    }
    double as_double() const {
        if (type != Type::Number) throw std::runtime_error("json: not a number");
        return is_int ? (double)i : d;
    }
    const std::string& as_string() const {
        if (type != Type::String) throw std::runtime_error("json: not a string");
        return s;
    }
    bool as_bool() const {
        if (type != Type::Bool) throw std::runtime_error("json: not a bool");
        return b;
    }

    static Json parse(std::string_view text) {
        size_t pos = 0;
        Json v = parse_value(text, pos);
        skip_ws(text, pos);
        if (pos != text.size()) throw std::runtime_error("json: trailing data at byte " + std::to_string(pos));
        return v;
    }

    std::string dump(int indent = -1, int depth = 0) const {
        std::string out;
        dump_to(out, indent, depth);
        return out;
    }

private:
    static void skip_ws(std::string_view t, size_t& p) {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\r' || t[p] == '\n')) ++p;
    }
    [[noreturn]] static void fail(const std::string& msg, size_t pos) {
        throw std::runtime_error("json: " + msg + " at byte " + std::to_string(pos));
    }
    static Json parse_value(std::string_view t, size_t& p) {
        skip_ws(t, p);
        if (p >= t.size()) fail("unexpected end", p);
        char c = t[p];
        if (c == '{') return parse_object(t, p);
        if (c == '[') return parse_array(t, p);
        if (c == '"') return Json(parse_string(t, p));
        if (c == 't') { expect(t, p, "true"); return Json(true); }
        if (c == 'f') { expect(t, p, "false"); return Json(false); }
        if (c == 'n') { expect(t, p, "null"); return Json(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(t, p);
        fail("unexpected character", p);
    }
    static void expect(std::string_view t, size_t& p, std::string_view lit) {
        if (t.substr(p, lit.size()) != lit) fail("invalid literal", p);
        p += lit.size();
    }
    static Json parse_object(std::string_view t, size_t& p) {
        Json j = Json::object();
        ++p; // {
        skip_ws(t, p);
        if (p < t.size() && t[p] == '}') { ++p; return j; }
        while (true) {
            skip_ws(t, p);
            if (p >= t.size() || t[p] != '"') fail("expected object key", p);
            std::string key = parse_string(t, p);
            skip_ws(t, p);
            if (p >= t.size() || t[p] != ':') fail("expected ':'", p);
            ++p;
            j.obj[key] = parse_value(t, p);
            skip_ws(t, p);
            if (p >= t.size()) fail("unterminated object", p);
            if (t[p] == ',') { ++p; continue; }
            if (t[p] == '}') { ++p; return j; }
            fail("expected ',' or '}'", p);
        }
    }
    static Json parse_array(std::string_view t, size_t& p) {
        Json j = Json::array();
        ++p; // [
        skip_ws(t, p);
        if (p < t.size() && t[p] == ']') { ++p; return j; }
        while (true) {
            j.arr.push_back(parse_value(t, p));
            skip_ws(t, p);
            if (p >= t.size()) fail("unterminated array", p);
            if (t[p] == ',') { ++p; continue; }
            if (t[p] == ']') { ++p; return j; }
            fail("expected ',' or ']'", p);
        }
    }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    static uint32_t parse_hex4(std::string_view t, size_t& p) {
        if (p + 4 > t.size()) fail("bad \\u escape", p);
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = t[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else fail("bad hex digit", p - 1);
        }
        return v;
    }
    static std::string parse_string(std::string_view t, size_t& p) {
        ++p; // "
        std::string out;
        while (p < t.size()) {
            char c = t[p++];
            if (c == '"') return out;
            if ((unsigned char)c < 0x20) fail("control char in string", p - 1);
            if (c != '\\') { out.push_back(c); continue; }
            if (p >= t.size()) fail("unterminated escape", p);
            char e = t[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4(t, p);
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= t.size() && t[p] == '\\' && t[p+1] == 'u') {
                        size_t save = p; p += 2;
                        uint32_t lo = parse_hex4(t, p);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else p = save;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape", p - 1);
            }
        }
        fail("unterminated string", p);
    }
    static Json parse_number(std::string_view t, size_t& p) {
        size_t start = p;
        if (t[p] == '-') ++p;
        bool any = false;
        while (p < t.size() && std::isdigit((unsigned char)t[p])) { ++p; any = true; }
        bool is_float = false;
        if (p < t.size() && t[p] == '.') {
            is_float = true; ++p;
            while (p < t.size() && std::isdigit((unsigned char)t[p])) { ++p; any = true; }
        }
        if (p < t.size() && (t[p] == 'e' || t[p] == 'E')) {
            is_float = true; ++p;
            if (p < t.size() && (t[p] == '+' || t[p] == '-')) ++p;
            while (p < t.size() && std::isdigit((unsigned char)t[p])) ++p;
        }
        if (!any) fail("bad number", start);
        std::string num(t.substr(start, p - start));
        double dv = std::strtod(num.c_str(), nullptr);
        if (!is_float) {
            errno = 0;
            char* end = nullptr;
            long long iv = std::strtoll(num.c_str(), &end, 10);
            if (errno == 0 && end && *end == '\0') {
                Json j; j.type = Type::Number; j.is_int = true; j.i = (int64_t)iv; j.d = (double)iv; return j;
            }
        }
        Json j; j.type = Type::Number; j.is_int = false; j.d = dv; return j;
    }
    static void escape_string(std::string& out, const std::string& s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
                    } else out.push_back((char)c);
            }
        }
        out.push_back('"');
    }
    void dump_to(std::string& out, int indent, int depth) const {
        auto nl = [&](int d) {
            if (indent >= 0) { out.push_back('\n'); out.append((size_t)(d * indent), ' '); }
        };
        switch (type) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += b ? "true" : "false"; break;
            case Type::Number:
                if (is_int) out += std::to_string(i);
                else { char buf[64]; snprintf(buf, sizeof(buf), "%.17g", d); out += buf; }
                break;
            case Type::String: escape_string(out, s); break;
            case Type::Array: {
                out.push_back('[');
                for (size_t k = 0; k < arr.size(); ++k) {
                    if (k) out.push_back(',');
                    nl(depth + 1); arr[k].dump_to(out, indent, depth + 1);
                }
                if (indent >= 0 && !arr.empty()) nl(depth);
                out.push_back(']');
                break;
            }
            case Type::Object: {
                out.push_back('{');
                bool first = true;
                for (auto& kv : obj) {
                    if (!first) out.push_back(',');
                    first = false;
                    nl(depth + 1); escape_string(out, kv.first); out.push_back(':');
                    if (indent >= 0) out.push_back(' ');
                    kv.second.dump_to(out, indent, depth + 1);
                }
                if (indent >= 0 && !obj.empty()) nl(depth);
                out.push_back('}');
                break;
            }
        }
    }
};

} // namespace xxq
