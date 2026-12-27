// Nothing is here twice. This finds whatever is, and git runs it before every commit, so that it stays that way. It looks at what git's index holds: what a commit would take.
//
// It looks for the same file in two places (from 100 characters up), the same piece of code (36 words and signs in a row, or 25 in a stylesheet), the same code with other names and
// numbers in it (75 in a row), and the same sentence in texts and comments (17 words in a row). Spaces, line ends and comments make no difference to code.
//
// What's short gets copied the most, and all of that misses it. So it also looks for a small function that's in two files (from 12 words up, with 9 in 10 of them the same, whatever it
// calls what it's given), the same names one after another (4), and the same message. There's no list of exceptions on purpose: if two places need something, it goes in one of them,
// and the other one uses it. Other repositories build it from here, without a copy of it.
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <json-c/json.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <vector>
#include <set>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <cwchar>
#include <cwctype>
#include <clocale>
#include <cerrno>
#include <csignal>
#include <cctype>
#include <climits>
#include <utility>
#include <tuple>
#include <string_view>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
using namespace std;
using Words = vector<string>;
using Names = unordered_set<string>;
struct Re {
    pcre2_code *c;
    pcre2_match_data *data;
    Re(string pat) {
        int err;
        size_t pos;
        c = pcre2_compile((PCRE2_SPTR)pat.data(), pat.size(), PCRE2_UTF | PCRE2_UCP, &err, &pos, nullptr);
        if (!c)
            throw runtime_error("regex " + pat + " " + to_string(err) + " at " + to_string(pos));
        pcre2_jit_compile(c, PCRE2_JIT_COMPLETE);
        data = pcre2_match_data_create_from_pattern(c, nullptr);
        if (!data)
            throw runtime_error("Cannot allocate regex buffers");
    }
    ~Re() {
        pcre2_match_data_free(data);
        pcre2_code_free(c);
    }
    Re(const Re &) = delete;
    template <class F> void scan(const string &s, F f) const {
        size_t at = 0;
        while (at < s.size()) {
            int n = pcre2_match(c, (PCRE2_SPTR)s.data(), s.size(), at, PCRE2_NO_UTF_CHECK, data, nullptr);
            if (n == PCRE2_ERROR_NOMATCH)
                break;
            if (n < 0)
                throw runtime_error("regex error " + to_string(n));
            auto p = pcre2_get_ovector_pointer(data);
            if (p[1] <= at)
                throw runtime_error("empty match");
            f(p);
            at = p[1];
        }
    }
    bool matches(const string &s) const {
        int n = pcre2_match(c, (PCRE2_SPTR)s.data(), s.size(), 0, PCRE2_NO_UTF_CHECK, data, nullptr);
        if (n < 0 && n != PCRE2_ERROR_NOMATCH)
            throw runtime_error("regex error " + to_string(n));
        return n > 0;
    }
};
const Re word(R"r("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\w+|[^\w\s])r");
const Re cmtC(R"r((?s)//[^\n]*|/\*.*?\*/|@\*.*?\*@)r");
const Re cmtHash(R"r((?m)(?:^|(?<=\s))#[^\n]*|"""(?:.|\n)*?""")r");
const Re cmtXml(R"r((?s)<!--.*?-->)r");
const Re needs(
    R"r((?m)^\s*(?:(?:global )?using [\w.= ]+;|@(?:using|inherits|namespace) (?:static )?[\w.]+|import [\w., ]+|from \w[\w.]* import [\w., ]+|namespace [\w.]+;?)\s*$)r");
const Re stripTags(R"r(</?\w[^>\n]*>|[/#*])r"), name(R"r(^[^\W\d]\w*$)r");
const Re messageText(R"r(^[\w\s.,:;!?'’…%·×–—-]+\z)r"), placeholder(R"r(\{\w+\})r"), part("\\w+"),
    segments("\\S+");
const Re pymethod(R"r((?m)^([ \t]*)def \w+\((.*?)\)(?: *->[^:\n]*)?:(.*(?:\n(?:\1[ \t]+.*|[ \t]*$))*))r");
const Re digit("^\\d");
const Re includeDirective(R"r((?m)^[ \t]*#[ \t]*include\b[^\n]*)r");
Names names(string s) {
    istringstream in(s);
    Names a;
    while (in >> s)
        a.insert(s);
    return a;
}
auto kept =
    names("if else for foreach while do return new var let switch case break continue static readonly public "
          "private const void float int bool string this in out ref is not and or with def import from");
auto others = []() {
    auto a = kept;
    for (auto &s :
         names("using lock catch fixed when nameof typeof sizeof await throw elif assert print lambda yield"))
        a.insert(s);
    for (auto &s : names("void float int bool string static public private"))
        a.erase(s);
    return a;
}();
// Git sends one NUL-terminated index record per path. Only the hexadecimal
// object IDs go to cat-file. No paths are passed through a shell.
class Git {
    pid_t pid = -1;
    FILE *requests = nullptr;
    FILE *responses = nullptr;
    int closeAndWait() {
        if (requests) {
            fclose(requests);
            requests = nullptr;
        }
        if (responses) {
            fclose(responses);
            responses = nullptr;
        }
        if (pid <= 0)
            return -1;
        int status = 0;
        pid_t result;
        do {
            result = waitpid(pid, &status, 0);
        } while (result < 0 && errno == EINTR);
        pid = -1;
        return result > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

  public:
    explicit Git(Words args) {
        vector<char *> argv;
        for (auto &arg : args)
            argv.push_back(arg.data());
        argv.push_back(nullptr);
        int in[2], out[2];
        if (pipe(in) || pipe(out))
            throw runtime_error("pipe failed");
        posix_spawn_file_actions_t actions;
        if (posix_spawn_file_actions_init(&actions) ||
            posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO) ||
            posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO))
            throw runtime_error("git pipe setup failed");
        for (auto fd : {in[0], in[1], out[0], out[1]})
            if (fd > STDERR_FILENO && posix_spawn_file_actions_addclose(&actions, fd))
                throw runtime_error("Cannot close inherited pipe in child");
        auto err = posix_spawnp(&pid, "git", &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        close(in[0]);
        close(out[1]);
        if (err)
            throw runtime_error("Cannot start git");
        requests = fdopen(in[1], "w");
        responses = fdopen(out[0], "r");
        if (!requests || !responses)
            throw runtime_error("git stream setup failed");
    }
    Git(const Git &) = delete;
    ~Git() { closeAndWait(); }
    void finish() {
        if (closeAndWait() != 0)
            throw runtime_error("git command failed");
    }
    string listing() {
        string s;
        char buffer[65536];
        size_t n;
        while ((n = fread(buffer, 1, sizeof buffer, responses)))
            s.append(buffer, n);
        if (ferror(responses) || (!s.empty() && s.back() != 0))
            throw runtime_error("invalid git listing");
        finish();
        return s;
    }
    string blob(const string &sha) {
        if (fprintf(requests, "%s\n", sha.c_str()) < 0 || fflush(requests))
            throw runtime_error("git request failed");
        char line[256];
        if (!fgets(line, sizeof line, responses))
            throw runtime_error("missing git response");
        istringstream header(line);
        string oid, kind, extra;
        size_t n;
        if (!(header >> oid >> kind >> n) || oid != sha || kind != "blob" || header >> extra)
            throw runtime_error("malformed blob header");
        string bytes(n, 0);
        if (fread(bytes.data(), 1, n, responses) != n || fgetc(responses) != '\n')
            throw runtime_error("truncated git response");
        return bytes;
    }
};
void localeForText() {
    for (auto locale : {"", "C.UTF-8", "en_US.UTF-8", "UTF-8"}) {
        if (!setlocale(LC_CTYPE, locale))
            continue;
        wchar_t c{};
        mbstate_t state{};
        if (mbrtowc(&c, "\xc3\xa9", 2, &state) == 2 && c == 0xe9)
            return;
    }
    throw runtime_error("UTF-8 locale required");
}
string lower(const string &s, bool makeLower = true) {
    string out;
    char b[MB_LEN_MAX];
    mbstate_t state{};
    for (size_t i = 0; i < s.size();) {
        wchar_t c;
        size_t n = mbrtowc(&c, s.data() + i, s.size() - i, &state);
        if (n > 4 || !n)
            throw runtime_error("Invalid UTF-8 text");
        i += n;
        if (makeLower)
            c = towlower(c);
        auto l = wcrtomb(b, c, &state);
        if (l > sizeof b)
            throw runtime_error("UTF-8 conversion failed");
        out.append(b, l);
    }
    return out;
}
string blank(const Re &pat, const string &in) {
    string out = in;
    pat.scan(in, [&](auto p) {
        for (size_t i = p[0]; i < p[1]; i++)
            if (out[i] != '\n')
                out[i] = ' ';
    });
    return out;
}
struct Tokens {
    Words xs;
    vector<int> lines;
    void add(string w, int l) {
        xs.push_back(std::move(w));
        lines.push_back(l);
    }
};
Tokens words(const string &s) {
    Tokens t;
    int l = 1;
    size_t prev = 0;
    word.scan(s, [&](auto p) {
        l += count(s.begin() + prev, s.begin() + p[0], '\n');
        prev = p[0];
        t.add(s.substr(p[0], p[1] - p[0]), l);
    });
    return t;
}
bool quote(const string &w) { return w[0] == '"' || w[0] == '\''; }
string nameless(const string &w) {
    if (kept.contains(w))
        return w;
    if (name.matches(w))
        return "name";
    if (digit.matches(w))
        return "1";
    if (quote(w))
        return "\"\"";
    return w;
}
string message(const string &s) {
    size_t at = 0;
    string y;
    placeholder.scan(s, [&](auto p) {
        y += s.substr(at, p[0] - at) + "x";
        at = p[1];
    });
    y += s.substr(at);
    if (!messageText.matches(y))
        return "";
    int n = 0;
    segments.scan(y, [&](auto) { n++; });
    if (n < 4)
        return "";
    string z = lower(y), out;
    part.scan(z, [&](auto p) {
        if (!out.empty())
            out += ' ';
        out += z.substr(p[0], p[1] - p[0]);
    });
    return out;
}
using Streams = map<string, Tokens>;
using Hit = tuple<int, string, string>;
using Hits = vector<Hit>;
Hits repeats(const Streams &streams, int least, int kinds = 0) {
    Hits hits;
    unordered_map<string, int> ids;
    map<string, vector<int>> data;
    unordered_map<string_view, pair<const string *, int>> first;
    for (auto &[file, t] : streams) {
        auto &xs = data[file];
        xs.reserve(t.xs.size());
        for (auto &w : t.xs)
            xs.push_back(ids.try_emplace(w, int(ids.size())).first->second);
        int covered = 0;
        for (int at = 0; at + least <= int(xs.size()); at++) {
            auto key = string_view(reinterpret_cast<const char *>(xs.data() + at), least * sizeof(int));
            auto [it, inserted] = first.try_emplace(key, &file, at);
            auto [other, start] = it->second;
            if (inserted || at < covered || (other == &file && at - start < least))
                continue;
            if (kinds && int(unordered_set<int>(xs.begin() + at, xs.begin() + at + least).size()) < kinds)
                continue;
            auto &old = data[*other];
            int len = least;
            while (at + len < (int)xs.size() && start + len < (int)old.size() &&
                   (other != &file || start + len < at) && xs[at + len] == old[start + len])
                len++;
            covered = at + len;
            auto label = [&](const string &f, int i) {
                auto &l = streams.at(f).lines;
                return f + ":" + to_string(l[i]) + "-" + to_string(l[i + len - 1]);
            };
            hits.emplace_back(len, label(*other, start), label(file, at));
        }
    }
    sort(hits.rbegin(), hits.rend());
    return hits;
}
int ends(const Words &x, int i) {
    int d = 0;
    for (; i < (int)x.size(); i++) {
        auto &w = x[i];
        if (w == "(" || w == "[" || w == "{")
            d++;
        bool close = w == ")" || w == "]" || w == "}";
        if (close)
            d--;
        if (d < 0 || (d == 0 && (close || w == ";")))
            return i;
    }
    return int(x.size()) - 1;
}
Words plainly(const Words &given, Words body) {
    static auto decl = names("var int float string bool for");
    Names own;
    map<string, int> idx;
    for (size_t i = 0; i < given.size(); i++) {
        auto then = i + 1 == given.size() ? "," : given[i + 1];
        if (name.matches(given[i]) && (then == "," || then == "=" || then == ":"))
            own.insert(given[i]);
    }
    for (size_t i = 0; i < body.size(); i++) {
        auto &w = body[i];
        string prev = i ? body[i - 1] : "";
        bool equal = i + 1 < body.size() && body[i + 1] == "=" &&
                     (prev == "" || prev == ";" || prev == "{" || prev == "}");
        if (!kept.contains(w) && name.matches(w) && (decl.contains(prev) || equal))
            own.insert(w);
    }
    for (size_t i = 0; i < body.size(); i++)
        if (own.contains(body[i]) && (!i || body[i - 1] != "."))
            body[i] = to_string(idx.try_emplace(body[i], int(idx.size())).first->second);
    return body;
}
struct Func {
    string file, line;
    Words body;
};
void functions(vector<Func> &all, const string &file, const string &kind, const Tokens &t,
               const string &text) {
    auto add = [&](Words args, Words body, int a, int b) {
        if (body.size() >= 12)
            all.push_back(
                {file, file + ":" + to_string(a) + "-" + to_string(b), plainly(args, std::move(body))});
    };
    if (kind == "py") {
        pymethod.scan(text, [&](auto p) {
            int a = 1 + count(text.begin(), text.begin() + p[0], '\n');
            string body = text.substr(p[6], p[7] - p[6]);
            while (body.size() && isspace((unsigned char)body.back()))
                body.pop_back();
            add(words(text.substr(p[4], p[5] - p[4])).xs, words(body).xs, a,
                a + count(body.begin(), body.end(), '\n'));
        });
        return;
    }
    auto &x = t.xs;
    for (int i = 2; i < (int)x.size() - 4; i++) {
        if (x[i] != "(" || !name.matches(x[i - 1]) || others.contains(x[i - 1]) || others.contains(x[i - 2]))
            continue;
        if (!(name.matches(x[i - 2]) || x[i - 2] == ">" || x[i - 2] == "]" || x[i - 2] == "?" ||
              x[i - 2] == ")"))
            continue;
        int to = ends(x, i);
        if (to + 3 >= (int)x.size())
            continue;
        int start = x[to + 1] == "{" ? to + 1 : x[to + 1] == "=" && x[to + 2] == ">" ? to + 3 : 0;
        if (start) {
            int last = ends(x, start);
            add(Words(x.begin() + i + 1, x.begin() + to), Words(x.begin() + start, x.begin() + last),
                t.lines[i - 1], t.lines[last]);
        }
    }
}
int matched(const Words &x, const Words &y, int a, int b, int c, int d) {
    int bi = a, bj = c, best = 0;
    vector<int> run(d - c + 1);
    for (int i = a; i < b; i++) {
        int last = 0;
        for (int j = c; j < d; j++) {
            int old = run[j - c + 1];
            int k = run[j - c + 1] = x[i] == y[j] ? last + 1 : 0;
            last = old;
            if (k > best) {
                bi = i - k + 1;
                bj = j - k + 1;
                best = k;
            }
        }
    }
    if (!best)
        return 0;
    return best + matched(x, y, a, bi, c, bj) + matched(x, y, bi + best, b, bj + best, d);
}
Hits small(const vector<Func> &funcs) {
    map<array<string, 4>, vector<int>> index;
    map<pair<int, int>, int> shared;
    Hits out;
    for (int i = 0; i < int(funcs.size()); i++) {
        auto &t = funcs[i].body;
        for (size_t at = 3; at < t.size(); at++) {
            auto &refs = index[{t[at - 3], t[at - 2], t[at - 1], t[at]}];
            if (refs.empty() || refs.back() != i)
                refs.push_back(i);
        }
    }
    for (auto &[key, w] : index)
        if (w.size() <= 60)
            for (size_t i = 0; i < w.size(); i++)
                for (size_t j = i + 1; j < w.size(); j++)
                    shared[{w[i], w[j]}]++;
    for (auto &[pair, runs] : shared) {
        auto &one = funcs[pair.first];
        auto &two = funcs[pair.second];
        int a = one.body.size(), b = two.body.size();
        if (one.file == two.file || runs < min(a, b) * (4 * .9 - 3) - 3 || double(a) / b < .9 ||
            double(a) / b > 1 / .9)
            continue;
        if (2. * matched(one.body, two.body, 0, a, 0, b) / (a + b) >= .9)
            out.emplace_back(min(a, b), one.line, two.line);
    }
    sort(out.rbegin(), out.rend());
    return out;
}
int main() try {
    localeForText();
    auto files = Git({"git", "ls-files", "-s", "-z"}).listing();
    Git batch({"git", "cat-file", "--batch"});
    signal(SIGPIPE, SIG_IGN);
    map<string, Words> same, meant;
    map<Words, Words> lists;
    Streams code, styles, said, alike;
    vector<Func> functionsFound;
    static auto c = names("cs razor scss shader slang js"), h = names("py sh yml toml"),
                xml = names("props csproj targets"), func = names("cs razor shader slang py"),
                native = names("c cc h cpp hpp cxx hxx hh");
    istringstream gitIndex(files);
    string line;
    int total = 0;
    while (getline(gitIndex, line, '\0')) {
        auto tab = line.find('\t');
        if (tab == string::npos || tab + 1 == line.size())
            throw runtime_error("Malformed index record");
        auto file = line.substr(tab + 1);
        string mode, sha, stage;
        istringstream meta(line.substr(0, tab));
        meta >> mode >> sha >> stage;
        if (stage != "0")
            throw runtime_error("unmerged index " + file);
        if (mode != "100644" && mode != "100755")
            continue;
        if (sha.empty() || sha.find_first_not_of("0123456789abcdef") != string::npos)
            throw runtime_error("invalid blob");
        string data = batch.blob(sha), plain;
        if (data.find('\0') == string::npos) {
            bool gap = false;
            for (unsigned char ch : data)
                if (ch == ' ' || (ch >= 9 && ch <= 13))
                    gap = true;
                else {
                    if (gap && !plain.empty())
                        plain += ' ';
                    gap = false;
                    plain += char(ch);
                }
        }
        auto &key = plain.empty() ? data : plain;
        if (key.size() >= 100) {
            auto &files = same[key];
            files.push_back(file);
            total++;
            if (files.size() > 1)
                continue;
        }
        if (plain.empty())
            continue;
        auto leaf = file.substr(file.find_last_of('/') + 1);
        string kind = leaf.find('.') == string::npos ? "" : leaf.substr(leaf.find_last_of('.') + 1);
        bool cpp = native.contains(kind);
        auto cm = cpp || c.contains(kind) ? &cmtC
                  : h.contains(kind)      ? &cmtHash
                  : xml.contains(kind)    ? &cmtXml
                                          : nullptr;
        bool localized = kind == "json" && file.find("/en/") != string::npos;
        if (!cm && !localized && kind != "" && kind != "md" && kind != "txt")
            continue;
        string text;
        try {
            text = lower(data, false);
        } catch (const exception &error) {
            throw runtime_error(file + ": " + error.what());
        }
        if (localized) {
            if (text.starts_with("\xef\xbb\xbf"))
                text.erase(0, 3);
            auto doc = json_tokener_parse(text.c_str());
            if (!doc || !json_object_is_type(doc, json_type_object))
                throw runtime_error("bad locale JSON " + file);
            json_object_object_foreach(doc, k, v) {
                auto m = message(v ? json_object_get_string(v) : "None");
                if (!m.empty())
                    meant[m].push_back(file + ": " + k);
            }
            json_object_put(doc);
        }
        if (!cm && kind != "" && kind != "md" && kind != "txt")
            continue;
        if (cm) {
            auto only = blank(needs, blank(*cm, text));
            if (cpp)
                only = blank(includeDirective, only);
            auto &t = code[file];
            t = words(only);
            if (kind == "scss")
                styles[file] = t;
            if (cpp || func.contains(kind))
                functions(functionsFound, file, kind, t, only);
            auto &a = alike[file];
            Words row;
            size_t after = 0;
            for (size_t i = 0; i < t.xs.size(); i++) {
                auto &w = t.xs[i];
                a.add(nameless(w), t.lines[i]);
                if (quote(w) && w.size() > 2) {
                    auto q = w.substr(1, w.size() - 2), location = file + ":" + to_string(t.lines[i]);
                    auto m = message(q);
                    if (!m.empty())
                        meant[m].push_back(location);
                    if (after != i)
                        row.clear();
                    after = i + 1;
                    row.push_back(q);
                    if (row.size() > 4)
                        row.erase(row.begin());
                    if (row.size() == 4 && set<string>(row.begin(), row.end()).size() > 2)
                        lists[row].push_back(location);
                } else if (w == "," && after == i)
                    after = i + 1;
            }
            istringstream source(text);
            text = "";
            string rowText;
            while (getline(source, rowText)) {
                cm->scan(rowText, [&](auto p) { text += rowText.substr(p[0], p[1] - p[0]) + " "; });
                text += '\n';
            }
            text = blank(stripTags, text);
        }
        auto t = words(text);
        auto &st = said[file];
        for (size_t i = 0; i < t.xs.size(); i++) {
            auto &w = t.xs[i];
            if (w[0] != '_' && part.matches(w) && !quote(w))
                st.add(lower(w), t.lines[i]);
        }
    }
    batch.finish();
    int filesFound = 0, pieces = 0;
    for (auto &[key, places] : same)
        if (places.size() > 1) {
            filesFound += places.size() - 1;
            cout << "the same file:";
            for (auto &s : places)
                cout << " " << s;
            cout << "\n";
        }
    set<pair<string, string>> locations;
    auto emit = [&](string what, const Hits &hits, bool dedup = false) {
        for (auto &[n, a, b] : hits) {
            if (dedup && locations.contains({a, b}))
                continue;
            cout << what << ", " << n << " words: " << a << " and " << b << "\n";
            locations.insert({a, b});
            pieces++;
        }
    };
    emit("the same code", repeats(code, 36));
    emit("the same sentence", repeats(said, 17));
    emit("the same code with other names", repeats(alike, 75, 14), true);
    emit("the same style", repeats(styles, 25));
    emit("nearly the same function", small(functionsFound));
    auto twice = [&](const Words &v, const string &label, int length) {
        for (size_t i = 1; i < v.size(); i++)
            if (v[i] != v.front())
                emit(label, {{length, v.front(), v[i]}});
    };
    for (auto &[k, v] : lists)
        twice(v, "the same list", 4);
    for (auto &[k, v] : meant)
        twice(v, "the same message", int(count(k.begin(), k.end(), ' ') + 1));
    if (filesFound || pieces) {
        cout << filesFound << " files and " << pieces
             << " pieces are here twice. Keep one of each, and use it from the other place.\n";
        return 1;
    }
    cout << "Nothing is here twice, in " << total << " files.\n";
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 2;
}
