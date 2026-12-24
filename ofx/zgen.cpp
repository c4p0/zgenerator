// SPDX-FileCopyrightText: 2026 Hector Capossiello
// SPDX-License-Identifier: AGPL-3.0-only
//
// ZGen for OpenFX hosts (Natron, Nuke, Resolve...) on Linux, Windows and macOS. The buttons run `zgen` or
// `zgen-queue` in another process; the image of the node is the Z that they write.

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <crt_externs.h>
#define environ (*_NSGetEnviron())  // a plugin cannot use the variable
#define st_mtim st_mtimespec
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <list>
#include <map>
#include <memory>
#include <mutex>

#include "ofxImageEffect.h"
#include "ofxMessage.h"
#include "ofxProgress.h"
#include "zexr.h"
#ifdef _WIN32
#include "win.h"
#elif !defined(__APPLE__)
extern char **environ;
#endif

namespace {

OfxHost *host = nullptr;
OfxPropertySuiteV1 *props = nullptr;
OfxImageEffectSuiteV1 *fx = nullptr;
OfxParameterSuiteV1 *params = nullptr;
OfxMessageSuiteV1 *messages = nullptr;
OfxMessageSuiteV2 *persistent = nullptr;
OfxProgressSuiteV1 *progress = nullptr;

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};
using Args = std::vector<std::string>;

// --- Files ------------------------------------------------------------------------------------

#ifndef _WIN32
bool exists(const std::string &p) { return access(p.c_str(), F_OK) == 0; }
bool is_absolute(const std::string &p) { return p[0] == '/'; }
std::string clean_path(const std::string &p) { return p; }

bool file_info(const std::string &p, int64_t &mtime, int64_t &size) {
    struct stat st;
    if (stat(p.c_str(), &st) != 0) return false;
    mtime = st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec, size = st.st_size;
    return true;
}

std::string variable(const char *name) {
    const char *v = getenv(name);
    return v ? v : "";
}

std::string installed_folder() {
#ifdef __APPLE__  // where launcher.sh lets the plugin be installed from
    const std::string bin = "/Applications/zgenerator.app/Contents/Resources/bin", own = variable("HOME") + bin;
    return !exists(bin) && exists(own) ? own : bin;
#else
    return "/usr/bin";
#endif
}
#endif

std::string lower(std::string s) {
    for (char &c : s)
        if (c >= 'A' && c <= 'Z') c += 32;
    return s;
}

std::string extension(const std::string &p) {
    const size_t dot = p.rfind('.');
    return dot == std::string::npos || p.find('/', dot) != std::string::npos ? "" : lower(p.substr(dot));
}

bool is_video(const std::string &p) {
    static const char *known[] = {".mov", ".mp4", ".mkv", ".avi", ".mxf", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"};
    const std::string ext = extension(p);
    return std::any_of(std::begin(known), std::end(known), [&](const char *k) { return ext == k; });
}

bool digit(char c) { return c >= '0' && c <= '9'; }

// Position and length of #### or %04d in the file name, and the number of digits.
bool find_pattern(const std::string &p, size_t &at, size_t &len, int &pad) {
    const size_t name = p.rfind('/') == std::string::npos ? 0 : p.rfind('/') + 1;
    size_t end = p.rfind('#');
    if (end != std::string::npos && end >= name) {
        at = end;
        while (at > name && p[at - 1] == '#') at--;
        len = end - at + 1, pad = int(len);
        return true;
    }
    for (size_t i = p.size(); i-- > name;) {
        if (p[i] != '%') continue;
        size_t j = i + 1;
        int n = 0;
        while (j < p.size() && digit(p[j]) && n < 100) n = n * 10 + p[j++] - '0';
        if (j < p.size() && p[j] == 'd') {
            at = i, len = j - i + 1, pad = std::max(n, 1);
            return true;
        }
    }
    return false;
}

std::string frame_path(const std::string &pattern, int frame) {
    size_t at, len;
    int pad;
    if (!find_pattern(pattern, at, len, pad)) return pattern;
    std::string n = std::to_string(std::abs(frame));
    if (int(n.size()) < pad) n.insert(0, pad - n.size(), '0');
    return pattern.substr(0, at) + (frame < 0 ? "-" : "") + n + pattern.substr(at + len);
}

// A frame chosen in the file dialog stands for its whole sequence.
std::string as_sequence(const std::string &p) {
    size_t at, len;
    int pad;
    if (p.empty() || is_video(p) || extension(p).empty() || find_pattern(p, at, len, pad)) return p;
    size_t end = p.rfind('.'), start = end;
    while (start > 0 && digit(p[start - 1])) start--;
    return start == end ? p : p.substr(0, start) + std::string(end - start, '#') + p.substr(end);
}

std::string default_output(const std::string &source) {
    const size_t slash = source.rfind('/');
    std::string folder = slash == std::string::npos ? "." : source.substr(0, slash);
    std::string stem = source.substr(slash == std::string::npos ? 0 : slash + 1);
    size_t at, len;
    int pad;
    if (find_pattern(stem, at, len, pad)) {
        stem.resize(at);
        if (!stem.empty() && (stem.back() == '.' || stem.back() == '_')) stem.pop_back();
    } else if (stem.rfind('.') != std::string::npos) {
        stem.resize(stem.rfind('.'));
    }
    return folder + "/zgen/" + stem + "_z.####.exr";
}

// --- Reading the results ----------------------------------------------------------------------

using Image = std::shared_ptr<const zexr::Plane>;

// The host asks for a frame many times, by tiles and from several threads.
Image load(const std::string &path) {
    struct Entry {
        std::string path;
        int64_t mtime, size;
        Image image;
    };
    static std::mutex lock;
    static std::list<Entry> cache;
    int64_t mtime, size;
    if (!file_info(path, mtime, size)) return nullptr;
    std::lock_guard<std::mutex> hold(lock);
    for (auto it = cache.begin(); it != cache.end(); ++it)
        if (it->path == path && it->mtime == mtime && it->size == size) {
            cache.splice(cache.begin(), cache, it);
            return cache.front().image;
        }
    Image image = std::make_shared<zexr::Plane>(zexr::read(path));
    cache.remove_if([&](const Entry &e) { return e.path == path; });
    cache.push_front({path, mtime, size, image});
    if (cache.size() > 4) cache.pop_back();
    return image;
}

// --- Node -------------------------------------------------------------------------------------

struct Node {
    OfxImageEffectHandle effect;
    OfxParamSetHandle set = nullptr;

    explicit Node(OfxImageEffectHandle e) : effect(e) { fx->getParamSet(effect, &set); }

    OfxParamHandle param(const char *name) const {
        OfxParamHandle p = nullptr;
        if (params->paramGetHandle(set, name, &p, nullptr) != kOfxStatOK) throw Error(std::string("No parameter ") + name);
        return p;
    }
    int integer(const char *name) const {  // also choices and booleans
        int v = 0;
        params->paramGetValue(param(name), &v);
        return v;
    }
    double number(const char *name) const {
        double v = 0;
        params->paramGetValue(param(name), &v);
        return v;
    }
    std::string text(const char *name) const {
        char *v = nullptr;
        params->paramGetValue(param(name), &v);
        std::string s = v ? v : "";
        const size_t a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    std::string path(const char *name) const { return as_sequence(clean_path(text(name))); }
    std::string source() const { return path("source"); }
    std::string output() const {
        const std::string typed = path("output"), from = source();
        return !typed.empty() ? typed : from.empty() ? "" : default_output(from);
    }
    std::string result(double time) const {
        return frame_path(output(), int(std::lround(time)) + integer("frameOffset"));
    }
    void status(const std::string &s) const { params->paramSetValue(param("status"), s.c_str()); }
    // The files have changed without any parameter changing: this one makes the host render again.
    void refresh() const { params->paramSetValue(param("refresh"), integer("refresh") + 1); }
};

const char *MODES[] = {"relative", "metric", "inverse"};

// Always with a point, whatever the language of the host.
std::string num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.10g", v);
    std::string s = buf;
    std::replace(s.begin(), s.end(), ',', '.');
    return s;
}

Args arguments(const Node &n) {
    const std::string source = n.source(), mode = MODES[std::clamp(n.integer("mode"), 0, 2)];
    if (source.empty()) throw Error("Choose the video or sequence in 'File'");
    if (!is_absolute(source)) throw Error("'File' must be a full path: " + source);
    if (!is_absolute(n.output())) throw Error("'Z file' must be a full path: " + n.output());
    Args a = {source, "--output=" + n.output(), "--mode", mode};
    if (is_video(source)) a.push_back("--start-frame=" + std::to_string(n.integer("startFrame")));
    if (n.integer("useRange"))
        a.push_back("--frames=" + std::to_string(n.integer("firstFrame")) + "-" + std::to_string(n.integer("lastFrame")));
    const std::string space = n.text("colorspace"), cuts = n.text("cuts"), matte = n.path("matte");
    a.push_back("--colorspace=" + (space.empty() ? "auto" : space));
    a.push_back("--cuts=" + (cuts.empty() ? "none" : cuts));
    a.push_back("--size=" + std::to_string(n.integer("size")));
    if (mode == "relative") {
        if (n.integer("invert")) a.push_back("--invert");
    } else {
        const double focal = n.number("focal"), meters = n.number("refDistance");
        if (focal <= 0 && meters <= 0) throw Error("The " + mode + " mode needs the focal length or a measured distance");
        if (focal > 0) a.insert(a.end(), {"--focal-mm=" + num(focal), "--sensor-mm=" + num(n.number("sensor"))});
        if (meters > 0) {
            double x = 0, y = 0;
            params->paramGetValue(n.param("refPoint"), &x, &y);
            a.push_back("--ref-distance=" + std::to_string(n.integer("refFrame")) + "," + num(x) + "," + num(y) + "," + num(meters));
        }
        a.push_back("--max-distance=" + num(n.number("maxDistance")));
    }
    if (!matte.empty())
        a.insert(a.end(), {"--matte=" + matte, "--matte-offset=" + std::to_string(n.integer("matteOffset"))});
    if (!n.integer("refine")) a.push_back("--no-refine");
    if (n.integer("half")) a.push_back("--half");
    if (n.integer("allowMissing")) a.push_back("--allow-missing");
    if (n.integer("overwrite")) a.push_back("--overwrite");
    return a;
}

// --- Processes --------------------------------------------------------------------------------

std::string bundle;  // .../ZGen.ofx.bundle

std::string program(const std::string &name) {
    const std::string chosen = clean_path(variable("ZGEN_BIN"));
    std::string folder, end;
    if (!chosen.empty()) {
        folder = chosen.substr(0, chosen.rfind('/') + 1), end = extension(chosen);
    } else {
        std::ifstream f(bundle + "/Contents/Resources/zgen_folder");  // written by build.sh in the source code
        if (!std::getline(f, folder) || folder.empty()) folder = installed_folder();
        folder += "/";
#ifdef _WIN32
        end = ".exe";
#endif
    }
    const std::string p = name == "zgen" && !chosen.empty() ? chosen : folder + name + end;
    if (!exists(p)) throw Error(p + " not found. Install zgenerator, or set ZGEN_BIN to the path of zgen");
    return p;
}

#ifndef _WIN32
// Without the host's libraries, Python and OCIO config, which would break zgen's.
std::vector<char *> environment() {
    std::vector<char *> env;
    for (char **e = environ; *e; e++) {
        const std::string v = *e, name = v.substr(0, v.find('='));
        if (name == "LD_LIBRARY_PATH" || name == "LD_PRELOAD" || name == "PYTHONHOME" || name == "PYTHONPATH") continue;
        if (name.rfind("DYLD_", 0) == 0 || name == "__PYVENV_LAUNCHER__") continue;  // macOS
        if (name == "OCIO" && v.find("/Resources/OpenColorIO-Configs/") != std::string::npos) continue;
        env.push_back(*e);
    }
    env.push_back(nullptr);
    return env;
}

// Runs it and waits. tick(output so far) returns false to cancel. Returns the exit code, -1 if cancelled.
template <class F> int run(const std::string &exe, const Args &args, std::string &out, F tick) {
    int fd[2];
#ifdef __APPLE__
    if (pipe(fd) != 0) throw Error("Could not create a pipe");
    fcntl(fd[0], F_SETFD, FD_CLOEXEC), fcntl(fd[1], F_SETFD, FD_CLOEXEC);
#else
    if (pipe2(fd, O_CLOEXEC) != 0) throw Error("Could not create a pipe");
#endif
    std::vector<char *> argv = {const_cast<char *>(exe.c_str())};
    for (const auto &a : args) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    posix_spawn_file_actions_t files;
    posix_spawn_file_actions_init(&files);
    posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&files, fd[1], 1);
    posix_spawn_file_actions_adddup2(&files, fd[1], 2);
    // The host may ignore or block signals, and that is inherited: zgen could not be cancelled.
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    sigset_t none, all;
    sigemptyset(&none), sigfillset(&all);
    posix_spawnattr_setsigmask(&attr, &none);
    posix_spawnattr_setsigdefault(&attr, &all);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSID);
    pid_t pid = 0;
    const int failed = posix_spawn(&pid, exe.c_str(), &files, &attr, argv.data(), environment().data());
    posix_spawn_file_actions_destroy(&files);
    posix_spawnattr_destroy(&attr);
    close(fd[1]);
    if (failed) {
        close(fd[0]);
        throw Error("Could not start " + exe + ": " + std::strerror(failed));
    }
    bool cancelled = false;
    auto last = std::chrono::steady_clock::now();
    for (;;) {
        pollfd p = {fd[0], POLLIN, 0};
        if (poll(&p, 1, 100) > 0) {
            char buf[4096];
            const ssize_t got = read(fd[0], buf, sizeof buf);
            if (got <= 0 && !(got < 0 && errno == EINTR)) break;
            if (got > 0) out.append(buf, got);
            if (out.size() > 32768) out.erase(0, out.size() - 16384);
        }
        const auto now = std::chrono::steady_clock::now();
        if (!cancelled && now - last > std::chrono::milliseconds(100)) {
            last = now;
            if (!tick(out)) {
                cancelled = true;
                kill(pid, SIGTERM);  // zgen saves what is done and ends
            }
        }
    }
    close(fd[0]);
    int code = 0;
    while (waitpid(pid, &code, 0) < 0 && errno == EINTR) {}
    return cancelled ? -1 : WIFEXITED(code) ? WEXITSTATUS(code) : 128 + WTERMSIG(code);
}
#endif

// Last line that explains the error.
std::string reason(const std::string &out, int code) {
    std::string found, line;
    for (char c : out + "\n") {
        if (c != '\n' && c != '\r') {
            line += c;
            continue;
        }
        const size_t at = line.find("rror: ");
        if (at != std::string::npos && (at == 1 || line.rfind("zgen", 0) == 0)) found = line.substr(at + 6);
        line.clear();
    }
    if (!found.empty()) return found;
    return "zgen exited with code " + std::to_string(code) + ". " + out.substr(out.size() > 600 ? out.size() - 600 : 0);
}

// "Depth:  45%|####   | 9/20" -> total percentage, as in the other interfaces.
void parse_progress(const std::string &out, double &total) {
    static const struct { const char *name; double start, span; } phases[] = {
        {"Reading:", 0, .2}, {"Depth:", .2, .2}, {"Writing:", .4, .6}};
    size_t best = 0;
    for (const auto &p : phases) {
        const size_t at = out.rfind(p.name);
        if (at == std::string::npos || at < best) continue;
        size_t i = at + std::strlen(p.name);
        while (i < out.size() && out[i] == ' ') i++;
        int n = 0;
        const size_t digits = i;
        while (i < out.size() && digit(out[i]) && i - digits < 3) n = n * 10 + out[i++] - '0';
        if (i == digits || i >= out.size() || out[i] != '%') continue;
        best = at, total = std::max(total, p.start + p.span * n / 100);
    }
}

// The text goes as the format itself: Natron 2.5 loses the arguments and would show it empty.
std::string as_format(const std::string &text) {
    std::string s;
    for (char c : text) s += c == '%' ? "%%" : std::string(1, c);
    return s;
}

// Natron keeps working while the progress is shown: the user can click again, or delete the node.
OfxImageEffectHandle running = nullptr;

struct Running {
    explicit Running(OfxImageEffectHandle e) {
        if (running) throw Error("Another Z is being generated. Wait, or use Send to queue");
        running = e;
    }
    ~Running() { running = nullptr; }
};

void generate(const Node &n) {
    const Running mark(n.effect);
    const Args args = arguments(n);
    const std::string exe = program("zgen");
    std::string out;
    double done = 0;
    const bool shown = progress && progress->progressStart(n.effect, "Generating Z") == kOfxStatOK;
    int code;
    try {
        code = run(exe, args, out, [&](const std::string &text) {
            parse_progress(text, done);
            if (!running) return false;  // the node no longer exists
            return !shown || progress->progressUpdate(n.effect, done) != kOfxStatReplyNo;
        });
    } catch (...) {
        if (shown && running) progress->progressEnd(n.effect);
        throw;
    }
    if (!running) return;
    if (shown) progress->progressEnd(n.effect);
    n.refresh();
    if (code > 0) throw Error(reason(out, code));
    n.status(code < 0 ? "Cancelled. Generate again to continue" : "Done: " + n.output());
}

void enqueue(const Node &n) {
    Args args = arguments(n);
    args.insert(args.begin(), {"add", "--"});
    std::string out;
    const auto start = std::chrono::steady_clock::now();
    const int code = run(program("zgen-queue"), args, out, [&](const std::string &) {
        return std::chrono::steady_clock::now() - start < std::chrono::seconds(60);
    });
    if (code < 0) throw Error("The queue does not answer");
    if (code) throw Error(reason(out, code));
    n.status("In the queue. When it ends, click Reload");
}

// --- Actions ----------------------------------------------------------------------------------

void set(OfxPropertySetHandle p, const char *name, const char *v, int i = 0) { props->propSetString(p, name, i, v); }
void set(OfxPropertySetHandle p, const char *name, int v, int i = 0) { props->propSetInt(p, name, i, v); }
void set(OfxPropertySetHandle p, const char *name, double v, int i = 0) { props->propSetDouble(p, name, i, v); }

OfxStatus on_load() {
    if (!host) return kOfxStatErrMissingHostFeature;
    auto suite = [](const char *name, int v) { return host->fetchSuite(host->host, name, v); };
    props = (OfxPropertySuiteV1 *)suite(kOfxPropertySuite, 1);
    fx = (OfxImageEffectSuiteV1 *)suite(kOfxImageEffectSuite, 1);
    params = (OfxParameterSuiteV1 *)suite(kOfxParameterSuite, 1);
    messages = (OfxMessageSuiteV1 *)suite(kOfxMessageSuite, 1);
    persistent = (OfxMessageSuiteV2 *)suite(kOfxMessageSuite, 2);
    progress = (OfxProgressSuiteV1 *)suite(kOfxProgressSuite, 1);
    return props && fx && params ? kOfxStatOK : kOfxStatErrMissingHostFeature;
}

OfxStatus describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle p;
    fx->getPropertySet(effect, &p);
    char *path = nullptr;
    if (props->propGetString(p, kOfxPluginPropFilePath, 0, &path) == kOfxStatOK && path) bundle = path;
    set(p, kOfxPropLabel, "ZGenOFX");
    set(p, kOfxImageEffectPluginPropGrouping, "zgenerator");
    set(p, kOfxPropPluginDescription,
        "Generates a Z channel from a video or an image sequence with zgenerator, and reads it.\n\n"
        "1. Choose the file: it is processed as it is on disk, without the nodes in between.\n"
        "2. Click Generate Z, or Send to queue to process it later without waiting.\n\n"
        "https://github.com/c4p0/zgenerator");
    set(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextGeneral, 0);
    set(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextFilter, 1);
    set(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextGenerator, 2);
    set(p, kOfxImageEffectPropSupportedPixelDepths, kOfxBitDepthFloat);
    set(p, kOfxImageEffectPluginRenderThreadSafety, kOfxImageEffectRenderFullySafe);
    set(p, kOfxImageEffectPluginPropHostFrameThreading, 1);
    set(p, kOfxImageEffectPropSupportsMultiResolution, 1);
    set(p, kOfxImageEffectPropSupportsTiles, 1);
    return kOfxStatOK;
}

struct Page {
    OfxParamSetHandle set_;
    const char *group = nullptr;

    OfxPropertySetHandle add(const char *type, const char *name, const char *label, const char *hint = "") {
        OfxPropertySetHandle p = nullptr;
        params->paramDefine(set_, type, name, &p);
        set(p, kOfxPropLabel, label);
        set(p, kOfxParamPropScriptName, name);
        if (*hint) set(p, kOfxParamPropHint, hint);
        if (group && std::string(type) != kOfxParamTypeGroup) set(p, kOfxParamPropParent, group);
        if (std::string(type) != kOfxParamTypeGroup && std::string(type) != kOfxParamTypePushButton) {
            set(p, kOfxParamPropAnimates, 0);
        }
        return p;
    }
    void open(const char *name, const char *label, bool shown) {
        set(add(kOfxParamTypeGroup, name, label), kOfxParamPropGroupOpen, int(shown));
        group = name;
    }
    void file(const char *name, const char *label, const char *hint, bool must_exist) {
        OfxPropertySetHandle p = add(kOfxParamTypeString, name, label, hint);
        set(p, kOfxParamPropStringMode, kOfxParamStringIsFilePath);
        set(p, kOfxParamPropStringFilePathExists, int(must_exist));
    }
    void text(const char *name, const char *label, const char *value, const char *hint) {
        set(add(kOfxParamTypeString, name, label, hint), kOfxParamPropDefault, value);
    }
    void integer(const char *name, const char *label, int value, int lo, int hi, const char *hint) {
        OfxPropertySetHandle p = add(kOfxParamTypeInteger, name, label, hint);
        set(p, kOfxParamPropDefault, value);
        set(p, kOfxParamPropMin, lo), set(p, kOfxParamPropDisplayMin, std::max(lo, -10000));
        set(p, kOfxParamPropMax, hi), set(p, kOfxParamPropDisplayMax, std::min(hi, 10000));
    }
    void number(const char *name, const char *label, double value, double lo, double hi, const char *hint) {
        OfxPropertySetHandle p = add(kOfxParamTypeDouble, name, label, hint);
        set(p, kOfxParamPropDefault, value);
        set(p, kOfxParamPropMin, lo), set(p, kOfxParamPropDisplayMin, lo);
        set(p, kOfxParamPropMax, hi), set(p, kOfxParamPropDisplayMax, std::min(hi, 1000.0));
    }
    void check(const char *name, const char *label, bool value, const char *hint) {
        set(add(kOfxParamTypeBoolean, name, label, hint), kOfxParamPropDefault, int(value));
    }
    void choice(const char *name, const char *label, std::initializer_list<const char *> options, const char *hint) {
        OfxPropertySetHandle p = add(kOfxParamTypeChoice, name, label, hint);
        int i = 0;
        for (const char *o : options) set(p, kOfxParamPropChoiceOption, o, i++);
        set(p, kOfxParamPropDefault, 0);
    }
};

OfxStatus describe_in_context(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    char *context = nullptr;
    props->propGetString(in, kOfxImageEffectPropContext, 0, &context);
    const std::string ctx = context ? context : "";
    OfxPropertySetHandle p;
    fx->clipDefine(effect, kOfxImageEffectOutputClipName, &p);
    set(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentRGBA, 0);
    set(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentRGB, 1);
    set(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentAlpha, 2);
    if (ctx != kOfxImageEffectContextGenerator) {
        fx->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &p);
        set(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentRGBA, 0);
        set(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentRGB, 1);
        if (ctx == kOfxImageEffectContextGeneral) set(p, kOfxImageClipPropOptional, 1);
    }

    Page d;
    fx->getParamSet(effect, &d.set_);
    d.open("inputGroup", "Input", true);
    d.file("source", "File", "Video or sequence to process. Choosing one frame takes the whole sequence", true);
    d.integer("startFrame", "First frame of video", 1, 0, 10000000, "Number given to the first frame of a video. Not used with sequences");
    d.check("useRange", "Limit range", false, "Process only from 'From' to 'To'");
    d.integer("firstFrame", "From", 1, 0, 10000000, "First frame to process");
    d.integer("lastFrame", "To", 100, 0, 10000000, "Last frame to process");
    d.text("colorspace", "Colorspace", "auto", "auto: EXR linear, others sRGB. Names: zgen --list-colorspaces");
    d.check("allowMissing", "Allow missing frames", false, "Process the existing ones");

    d.open("depthGroup", "Z channel", true);
    d.choice("mode", "Mode", {"Relative (0-1, 1 = near)", "Metric (Z in meters)", "Inverse (1/Z, in 1/m)"},
             "Metric and inverse need the focal length or a measured distance");
    d.check("invert", "Invert", false, "0 = near. Only in relative mode");
    d.text("cuts", "Cuts", "none", "none | auto | first frames of each shot: 1050,1100");
    d.check("refine", "Refine edges", true, "Using the RGB");
    d.integer("size", "Resolution", 518, 140, 2072, "Short side for the model. Higher: more detail, VRAM and time");

    d.open("cameraGroup", "Camera", false);
    d.number("focal", "Focal length (mm)", 0, 0, 100000, "0 = unknown");
    d.number("sensor", "Sensor width (mm)", 36, 0.1, 1000, "");
    d.number("refDistance", "Measured distance (m)", 0, 0, 1000000, "From the camera to the point. 0 = not used");
    p = d.add(kOfxParamTypeDouble2D, "refPoint", "Measured point", "Pixel of the original file, from the bottom left corner");
    set(p, kOfxParamPropDoubleType, kOfxParamDoubleTypeXYAbsolute);
    d.integer("refFrame", "Frame of the point", 1, 0, 10000000, "Frame in which it was measured");
    d.number("maxDistance", "Max. distance (m)", 1000, 0.1, 1000000, "Farther points and the sky are clipped here");

    d.open("matteGroup", "Subject matte", false);
    d.file("matte", "Matte", "Defines the edge of the subject in the Z", true);
    d.integer("matteOffset", "Matte offset", 0, -1000000, 1000000, "Matte frame minus plate frame");

    d.open("outputGroup", "Output", true);
    d.file("output", "Z file", "EXR sequence, e.g. /shots/z/sh010.####.exr. Empty: 'zgen' folder next to the source", false);
    d.check("half", "16-bit Z", false, "Much smaller files, with less precision in distant Z");
    d.check("overwrite", "Overwrite", false, "Replace EXRs from another run");
    d.choice("show", "Show", {"Z in RGB", "Source RGB, Z in alpha"}, "What this node outputs");
    d.choice("missing", "Missing Z", {"Error", "Black"}, "When the Z of a frame is not written yet");
    d.integer("frameOffset", "Frame offset", 0, -10000000, 10000000,
              "Z frame minus timeline frame. For hosts whose shots always start at 0 or 1");

    d.group = nullptr;
    d.add(kOfxParamTypePushButton, "generate", "Generate Z", "Cancelling keeps the finished work; generating again resumes");
    d.add(kOfxParamTypePushButton, "queue", "Send to queue", "Process it later: 'zgen-queue run' or the zgen-gui window");
    d.add(kOfxParamTypePushButton, "reload", "Reload", "Read the files again");
    p = d.add(kOfxParamTypeString, "status", "Status");
    set(p, kOfxParamPropStringMode, kOfxParamStringIsSingleLine);
    set(p, kOfxParamPropEnabled, 0);
    set(p, kOfxParamPropEvaluateOnChange, 0);
    set(p, kOfxParamPropPersistant, 0);
    p = d.add(kOfxParamTypeInteger, "refresh", "Refresh");
    set(p, kOfxParamPropSecret, 1);
    return kOfxStatOK;
}

// When a render fails, the edit, color and deliver pages of Resolve go on, with the image of
// another frame. Black can be seen; the Z of another frame cannot.
bool hides_errors() {
    char *name = nullptr;
    props->propGetString(host->host, kOfxPropName, 0, &name);
    return name && std::string(name).rfind("DaVinciResolve", 0) == 0;
}

// Hosts such as Resolve give every image the size of the timeline: there the Z is scaled
// to fit, with bands if needed, as those hosts do with the shot.
bool any_size() {
    int v = 0;
    props->propGetInt(host->host, kOfxImageEffectPropSupportsMultiResolution, 0, &v);
    return v != 0;
}

double pixel_aspect(OfxImageEffectHandle effect) {
    OfxImageClipHandle clip;
    OfxPropertySetHandle p;
    double v = 1;
    if (fx->clipGetHandle(effect, kOfxImageEffectOutputClipName, &clip, &p) == kOfxStatOK)
        props->propGetDouble(p, kOfxImagePropPixelAspectRatio, 0, &v);
    return v > 0 ? v : 1;
}

OfxStatus region(OfxImageEffectHandle effect, OfxPropertySetHandle in, OfxPropertySetHandle out) {
    if (!any_size()) return kOfxStatReplyDefault;
    double time = 0;
    props->propGetDouble(in, kOfxPropTime, 0, &time);
    Image z;
    try {
        z = load(Node(effect).result(time));
    } catch (const std::exception &) {}  // render() reports it
    if (!z) return kOfxStatReplyDefault;
    const double box[4] = {0, 0, z->width * pixel_aspect(effect), double(z->height)};
    props->propSetDoubleN(out, kOfxImageEffectPropRegionOfDefinition, 4, box);
    return kOfxStatOK;
}

OfxStatus preferences(OfxPropertySetHandle out) {
    set(out, kOfxImageEffectFrameVarying, 1);  // the Z moves even if the input is a still or nothing
    return kOfxStatOK;
}

struct Pixels {
    OfxPropertySetHandle handle = nullptr;
    char *data = nullptr;
    int row = 0, channels = 0, box[4] = {}, whole[4] = {};

    Pixels(OfxImageEffectHandle effect, const char *name, double time) {
        OfxImageClipHandle clip;
        if (fx->clipGetHandle(effect, name, &clip, nullptr) != kOfxStatOK) return;
        if (fx->clipGetImage(clip, time, nullptr, &handle) != kOfxStatOK || !handle) {
            handle = nullptr;
            return;
        }
        char *parts = nullptr, *depth = nullptr;
        props->propGetPointer(handle, kOfxImagePropData, 0, (void **)&data);
        props->propGetInt(handle, kOfxImagePropRowBytes, 0, &row);
        props->propGetIntN(handle, kOfxImagePropBounds, 4, box);
        props->propGetIntN(handle, kOfxImagePropRegionOfDefinition, 4, whole);
        props->propGetString(handle, kOfxImageEffectPropComponents, 0, &parts);
        props->propGetString(handle, kOfxImageEffectPropPixelDepth, 0, &depth);
        const std::string c = parts ? parts : "";
        channels = c == kOfxImageComponentRGBA ? 4 : c == kOfxImageComponentRGB ? 3 : c == kOfxImageComponentAlpha ? 1 : 0;
        // To a generator, Resolve gives RGBA images that say they have no components.
        const int width = box[2] - box[0];
        if (c == kOfxImageComponentNone && width > 0 && row / width / int(sizeof(float)) == 4) channels = 4;
        if (!depth || std::string(depth) != kOfxBitDepthFloat) data = nullptr;
    }
    ~Pixels() {
        if (handle) fx->clipReleaseImage(handle);
    }
    Pixels(const Pixels &) = delete;
    float *at(int x, int y) const {
        if (!data || x < box[0] || x >= box[2] || y < box[1] || y >= box[3]) return nullptr;
        return (float *)(data + int64_t(y - box[1]) * row) + int64_t(x - box[0]) * channels;
    }
};

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    const Node n(effect);
    double time = 0, scale[2] = {1, 1};
    int win[4];
    props->propGetDouble(in, kOfxPropTime, 0, &time);
    props->propGetDoubleN(in, kOfxImageEffectPropRenderScale, 2, scale);
    props->propGetIntN(in, kOfxImageEffectPropRenderWindow, 4, win);

    Image z;
    std::string problem;
    const std::string path = n.result(time);
    try {
        z = load(path);
        if (!z) problem = path.empty() ? "Choose the file and click Generate Z" : "There is no Z for this frame yet: " + path;
    } catch (const std::exception &e) {
        problem = "Could not read " + path + ": " + e.what();
    }
    if (!z && n.integer("missing") == 0) {
        if (persistent) persistent->setPersistentMessage(effect, kOfxMessageError, nullptr, as_format(problem).c_str());
        if (!hides_errors()) return kOfxStatFailed;
    } else if (persistent) {
        persistent->clearPersistentMessage(effect);
    }

    Pixels dst(effect, kOfxImageEffectOutputClipName, time);
    if (!dst.data || !dst.channels) return kOfxStatFailed;
    std::unique_ptr<Pixels> src;
    if (n.integer("show") == 1) src = std::make_unique<Pixels>(effect, kOfxImageEffectSimpleSourceClipName, time);
    // From the center of each pixel to that of the file. Nearest: averaging depths would invent
    // surfaces between the subject and the background.
    double kx = 1 / scale[0], ky = 1 / scale[1], x0 = 0, y0 = 0;
    if (z && !any_size() && dst.whole[2] > dst.whole[0] && dst.whole[3] > dst.whole[1]) {
        const double w = dst.whole[2] - dst.whole[0], h = dst.whole[3] - dst.whole[1], par = pixel_aspect(effect);
        ky = std::max(z->width / (w * par), z->height / h), kx = ky * par;
        x0 = dst.whole[0] + (w - z->width / kx) / 2, y0 = dst.whole[1] + (h - z->height / ky) / 2;
    }
    for (int y = win[1]; y < win[3]; y++) {
        if (fx->abort(effect)) break;
        const int64_t sy = z ? z->height - 1 - int64_t(std::floor((y - y0 + .5) * ky)) : 0;
        for (int x = win[0]; x < win[2]; x++) {
            float *d = dst.at(x, y);
            if (!d) continue;
            const int64_t sx = int64_t(std::floor((x - x0 + .5) * kx));
            const bool inside = z && sx >= 0 && sx < z->width && sy >= 0 && sy < z->height;
            const float v = inside ? z->z[size_t(sy * z->width + sx)] : 0.f;
            if (src) {
                const float *s = src->channels >= 3 ? src->at(x, y) : nullptr;
                for (int c = 0; c < dst.channels; c++) d[c] = c == 3 || dst.channels == 1 ? v : s ? s[c] : 0.f;
            } else {
                for (int c = 0; c < dst.channels; c++) d[c] = c == 3 ? (inside ? 1.f : 0.f) : v;
            }
        }
    }
    return kOfxStatOK;
}

OfxStatus changed(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    char *type = nullptr, *name = nullptr, *why = nullptr;
    props->propGetString(in, kOfxPropType, 0, &type);
    props->propGetString(in, kOfxPropName, 0, &name);
    props->propGetString(in, kOfxPropChangeReason, 0, &why);
    if (!type || !name || std::string(type) != kOfxTypeParameter) return kOfxStatReplyDefault;
    if (why && std::string(why) == kOfxChangeTime) return kOfxStatReplyDefault;
    const std::string what = name;
    const Node n(effect);
    try {
        if (what == "generate") generate(n);
        else if (what == "queue") enqueue(n);
        else if (what == "reload") n.refresh();
        else return kOfxStatReplyDefault;
    } catch (const std::exception &e) {
        n.status(std::string("Error: ") + e.what());
        if (messages) messages->message(effect, kOfxMessageError, nullptr, as_format(e.what()).c_str());
    }
    return kOfxStatOK;
}

OfxStatus entry(const char *action, const void *handle, OfxPropertySetHandle in, OfxPropertySetHandle out) {
    try {
        const std::string a = action;
        auto effect = (OfxImageEffectHandle)handle;
        if (a == kOfxActionLoad) return on_load();
        if (a == kOfxActionDescribe) return describe(effect);
        if (a == kOfxImageEffectActionDescribeInContext) return describe_in_context(effect, in);
        if (a == kOfxImageEffectActionRender) return render(effect, in);
        if (a == kOfxImageEffectActionGetRegionOfDefinition) return region(effect, in, out);
        if (a == kOfxImageEffectActionGetClipPreferences) return preferences(out);
        if (a == kOfxActionDestroyInstance && effect == running) running = nullptr;
        if (a == kOfxActionInstanceChanged) return changed(effect, in);
        // The edit and color pages of Resolve take the default reply as a failure here.
        if (a == kOfxActionCreateInstance || a == kOfxActionDestroyInstance || a == kOfxActionUnload) return kOfxStatOK;
    } catch (const std::bad_alloc &) {
        return kOfxStatErrMemory;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ZGenOFX: %s\n", e.what());
        return kOfxStatFailed;
    }
    return kOfxStatReplyDefault;
}

void set_host(OfxHost *h) { host = h; }

OfxPlugin plugin = {kOfxImageEffectPluginApi, 1, "com.github.c4p0.zgenerator", 1, 0, set_host, entry};

}  // namespace

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
EXPORT int OfxGetNumberOfPlugins(void) { return 1; }
EXPORT OfxPlugin *OfxGetPlugin(int i) { return i == 0 ? &plugin : nullptr; }
