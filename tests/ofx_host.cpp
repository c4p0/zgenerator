// SPDX-FileCopyrightText: 2026 Hector Capossiello
// SPDX-License-Identifier: AGPL-3.0-only
// Minimal OpenFX host for test_ofx.py. Includes the plugin to reach its functions too.
#include "../ofx/zgen.cpp"

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include <iostream>
#include <thread>

struct Value {
    std::string s;
    double d = 0;
    void *p = nullptr;
};
struct Props {
    std::map<std::string, std::map<int, Value>> v;
};
struct Param {
    std::string type;
    Props props;
    Value value[2];
};
struct Clip {
    Props props, image;
    bool connected = false;
};
struct Effect {
    Props props;
    std::map<std::string, Param> params;
    std::map<std::string, Clip> clips;
};

static int cancel_at = -1, updates = 0;
static double last_progress = 0;
static std::string last_message;
static OfxHost the_host;
static Props host_props;

#define P(h) reinterpret_cast<Props *>(h)
#define E(h) reinterpret_cast<Effect *>(h)
template <class T> static OfxStatus put(OfxPropertySetHandle h, const char *n, int i, T v) {
    Value &x = P(h)->v[n][i];
    if constexpr (std::is_same_v<T, const char *>) x.s = v;
    else if constexpr (std::is_same_v<T, void *>) x.p = v;
    else x.d = v;
    return kOfxStatOK;
}
static Value *get(OfxPropertySetHandle h, const char *n, int i) {
    auto a = P(h)->v.find(n);
    if (a == P(h)->v.end() || !a->second.count(i)) return nullptr;
    return &a->second[i];
}
static OfxStatus put_doubles(OfxPropertySetHandle h, const char *n, int c, const double *v) {
    for (int i = 0; i < c; i++) put(h, n, i, v[i]);
    return kOfxStatOK;
}
template <class T> static OfxStatus get_n(OfxPropertySetHandle h, const char *n, int c, T *v) {
    for (int i = 0; i < c; i++) {
        Value *x = get(h, n, i);
        if (!x) return kOfxStatErrUnknown;
        v[i] = T(x->d);
    }
    return kOfxStatOK;
}
template <class T> static OfxStatus get_1(OfxPropertySetHandle h, const char *n, int i, T *v) {
    Value *x = get(h, n, i);
    if (!x) return kOfxStatErrUnknown;
    *v = T(x->d);
    return kOfxStatOK;
}
static OfxStatus get_s(OfxPropertySetHandle h, const char *n, int i, char **v) {
    Value *x = get(h, n, i);
    if (!x) return kOfxStatErrUnknown;
    *v = x->s.data();
    return kOfxStatOK;
}
static OfxStatus get_p(OfxPropertySetHandle h, const char *n, int i, void **v) {
    Value *x = get(h, n, i);
    if (!x) return kOfxStatErrUnknown;
    *v = x->p;
    return kOfxStatOK;
}
static OfxStatus get_value(OfxParamHandle h, ...) {
    Param *p = reinterpret_cast<Param *>(h);
    va_list a;
    va_start(a, h);
    if (p->type == kOfxParamTypeString) *va_arg(a, char **) = p->value[0].s.data();
    else if (p->type == kOfxParamTypeDouble) *va_arg(a, double *) = p->value[0].d;
    else if (p->type == kOfxParamTypeDouble2D) {
        *va_arg(a, double *) = p->value[0].d;
        *va_arg(a, double *) = p->value[1].d;
    } else *va_arg(a, int *) = int(p->value[0].d);
    va_end(a);
    return kOfxStatOK;
}
static OfxStatus set_value(OfxParamHandle h, ...) {
    Param *p = reinterpret_cast<Param *>(h);
    va_list a;
    va_start(a, h);
    if (p->type == kOfxParamTypeString) p->value[0].s = va_arg(a, const char *);
    else if (p->type == kOfxParamTypeDouble) p->value[0].d = va_arg(a, double);
    else p->value[0].d = va_arg(a, int);
    va_end(a);
    return kOfxStatOK;
}

static OfxPropertySuiteV1 prop_suite;
static OfxImageEffectSuiteV1 fx_suite;
static OfxParameterSuiteV1 param_suite;
static OfxMessageSuiteV1 message_suite;
static OfxMessageSuiteV2 message_suite2;
static OfxProgressSuiteV1 progress_suite;

static OfxStatus message(void *, const char *, const char *, const char *format, ...) {
    char text[4096];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof text, format, a);
    va_end(a);
    last_message = text;
    return kOfxStatOK;
}

static const void *suite(OfxPropertySetHandle, const char *n, int v) {
    const std::string s = n;
    if (s == kOfxPropertySuite) return &prop_suite;
    if (s == kOfxImageEffectSuite) return &fx_suite;
    if (s == kOfxParameterSuite) return &param_suite;
    if (s == kOfxMessageSuite) return v == 2 ? (void *)&message_suite2 : &message_suite;
    if (s == kOfxProgressSuite) return &progress_suite;
    return nullptr;
}

static void setup() {
    prop_suite.propSetString = put<const char *>, prop_suite.propSetInt = put<int>;
    prop_suite.propSetDouble = put<double>, prop_suite.propSetDoubleN = put_doubles;
    prop_suite.propGetInt = get_1<int>, prop_suite.propGetDouble = get_1<double>;
    prop_suite.propGetIntN = get_n<int>, prop_suite.propGetDoubleN = get_n<double>;
    prop_suite.propGetString = get_s, prop_suite.propGetPointer = get_p;
    fx_suite.getPropertySet = [](OfxImageEffectHandle e, OfxPropertySetHandle *p) {
        *p = (OfxPropertySetHandle)&E(e)->props;
        return OfxStatus(kOfxStatOK);
    };
    fx_suite.getParamSet = [](OfxImageEffectHandle e, OfxParamSetHandle *p) {
        *p = (OfxParamSetHandle)e;
        return OfxStatus(kOfxStatOK);
    };
    fx_suite.clipDefine = [](OfxImageEffectHandle e, const char *n, OfxPropertySetHandle *p) {
        *p = (OfxPropertySetHandle)&E(e)->clips[n].props;
        return OfxStatus(kOfxStatOK);
    };
    fx_suite.clipGetHandle = [](OfxImageEffectHandle e, const char *n, OfxImageClipHandle *c, OfxPropertySetHandle *p) {
        auto it = E(e)->clips.find(n);
        if (it == E(e)->clips.end()) return OfxStatus(kOfxStatErrUnknown);
        *c = (OfxImageClipHandle)&it->second;
        if (p) *p = (OfxPropertySetHandle)&it->second.props;
        return OfxStatus(kOfxStatOK);
    };
    fx_suite.clipGetImage = [](OfxImageClipHandle c, OfxTime, const OfxRectD *, OfxPropertySetHandle *p) {
        Clip *k = reinterpret_cast<Clip *>(c);
        *p = (OfxPropertySetHandle)&k->image;
        return OfxStatus(k->connected ? kOfxStatOK : kOfxStatFailed);
    };
    fx_suite.clipReleaseImage = [](OfxPropertySetHandle) { return OfxStatus(kOfxStatOK); };
    fx_suite.abort = [](OfxImageEffectHandle) { return 0; };
    param_suite.paramDefine = [](OfxParamSetHandle s, const char *type, const char *n, OfxPropertySetHandle *p) {
        Param &x = E(s)->params[n];
        x.type = type;
        *p = (OfxPropertySetHandle)&x.props;
        return OfxStatus(kOfxStatOK);
    };
    param_suite.paramGetHandle = [](OfxParamSetHandle s, const char *n, OfxParamHandle *h, OfxPropertySetHandle *) {
        auto it = E(s)->params.find(n);
        if (it == E(s)->params.end()) return OfxStatus(kOfxStatErrUnknown);
        *h = (OfxParamHandle)&it->second;
        return OfxStatus(kOfxStatOK);
    };
    param_suite.paramGetValue = get_value, param_suite.paramSetValue = set_value;
    message_suite.message = message, message_suite2.message = message;
    message_suite2.setPersistentMessage = message;
    message_suite2.clearPersistentMessage = [](void *) { return OfxStatus(kOfxStatOK); };
    progress_suite.progressStart = [](void *, const char *) { return OfxStatus(kOfxStatOK); };
    progress_suite.progressEnd = [](void *) { return OfxStatus(kOfxStatOK); };
    progress_suite.progressUpdate = [](void *, double v) {
        last_progress = v;
        return OfxStatus(cancel_at >= 0 && updates++ >= cancel_at ? kOfxStatReplyNo : kOfxStatOK);
    };
    the_host = {(OfxPropertySetHandle)&host_props, suite};
}

// With an argument, the plugin is that file, loaded as the hosts do.
static OfxPlugin *load_plugin(int argc, char **argv) {
    if (argc > 1) {
#ifdef _WIN32
        HMODULE file = LoadLibraryW(wide(argv[1]).c_str());
        if (!file) return nullptr;
        return reinterpret_cast<OfxPlugin *(*)(int)>(reinterpret_cast<void *>(GetProcAddress(file, "OfxGetPlugin")))(0);
#else
        void *file = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!file) std::cerr << dlerror() << "\n";
        return file ? reinterpret_cast<OfxPlugin *(*)(int)>(dlsym(file, "OfxGetPlugin"))(0) : nullptr;
#endif
    }
    return OfxGetPlugin(0);
}

// One command per line, with tab separated fields. One answer per line.
int main(int argc, char **argv) {
    setup();
    OfxPlugin *p = load_plugin(argc, argv);
    if (!p) return 2;
    p->setHost(&the_host);
    Effect fxi;
    auto call = [&](const char *action, Props *in = nullptr, Props *out = nullptr) {
        return p->mainEntry(action, &fxi, (OfxPropertySetHandle)in, (OfxPropertySetHandle)out);
    };
    put((OfxPropertySetHandle)&fxi.props, kOfxPluginPropFilePath, 0, (const char *)"/nowhere");
    if (call(kOfxActionLoad) || call(kOfxActionDescribe)) return 1;
    Props context;
    put((OfxPropertySetHandle)&context, kOfxImageEffectPropContext, 0, (const char *)kOfxImageEffectContextGeneral);
    if (call(kOfxImageEffectActionDescribeInContext, &context)) return 1;
    for (auto &[name, x] : fxi.params)
        for (int i = 0; i < 2; i++)
            if (Value *d = get((OfxPropertySetHandle)&x.props, kOfxParamPropDefault, i)) x.value[i] = *d;

    if (call(kOfxActionCreateInstance) != kOfxStatOK) return 1;  // Resolve does not take the default reply
    const bool resolve = std::getenv("AS_RESOLVE");
    if (resolve) put((OfxPropertySetHandle)&host_props, kOfxPropName, 0, (const char *)"DaVinciResolve");

    std::string line;
    while (std::getline(std::cin, line)) {
        std::vector<std::string> a(1);
        for (char c : line)
            if (c == '\t') a.emplace_back();
            else a.back().push_back(c);
        try {
            if (a[0] == "set") {
                Param &x = fxi.params.at(a[1]);
                x.value[0].s = a[2];
                if (x.type != kOfxParamTypeString)
                    for (size_t i = 2; i < a.size(); i++) x.value[i - 2].d = std::stod(a[i]);
                std::cout << "ok";
            } else if (a[0] == "get") {
                std::cout << fxi.params.at(a[1]).value[0].s;
            } else if (a[0] == "args") {
                for (auto &s : arguments(Node((OfxImageEffectHandle)&fxi))) std::cout << s << '\t';
            } else if (a[0] == "output") {
                std::cout << default_output(a[1]) << '\t' << as_sequence(a[1]) << '\t' << frame_path(as_sequence(a[1]), std::stoi(a[2]));
            } else if (a[0] == "click") {
                Props in;
                auto h = (OfxPropertySetHandle)&in;
                put(h, kOfxPropType, 0, (const char *)kOfxTypeParameter);
                put(h, kOfxPropName, 0, a[1].c_str());
                put(h, kOfxPropChangeReason, 0, (const char *)kOfxChangeUserEdited);
                cancel_at = a.size() > 2 ? std::stoi(a[2]) : -1, updates = 0, last_progress = 0, last_message.clear();
                call(kOfxActionInstanceChanged, &in);
                std::cout << last_progress << '\t' << last_message;
            } else if (a[0] == "read") {
                zexr::Plane z = zexr::read(a[1]);
                double sum = 0;
                for (float v : z.z) sum += v;
                std::cout << z.width << '\t' << z.height << '\t' << sum;
            } else if (a[0] == "render") {
                // render FILE time scale width height components multiresolution tile threads
                const double time = std::stod(a[2]), scale[2] = {std::stod(a[3]), std::stod(a[3])};
                const int w = std::stoi(a[4]), h = std::stoi(a[5]), n = std::stoi(a[6]), tile = std::stoi(a[8]);
                put((OfxPropertySetHandle)&host_props, kOfxImageEffectPropSupportsMultiResolution, 0, std::stoi(a[7]));
                Props in, out;
                put((OfxPropertySetHandle)&in, kOfxPropTime, 0, time);
                put_doubles((OfxPropertySetHandle)&in, kOfxImageEffectPropRenderScale, 2, scale);
                double rod[4] = {-1, -1, -1, -1};
                if (call(kOfxImageEffectActionGetRegionOfDefinition, &in, &out) == kOfxStatOK)
                    get_n((OfxPropertySetHandle)&out, kOfxImageEffectPropRegionOfDefinition, 4, rod);
                // Bottom up rows with padding, and outside a mark that must survive.
                std::vector<float> dst(size_t(w * n + 3) * h, -7.f), src(size_t(w * n + 3) * h);
                for (size_t i = 0; i < src.size(); i++) src[i] = float(i);
                auto fill = [&](Clip &c, std::vector<float> &d) {
                    auto q = (OfxPropertySetHandle)&c.image;
                    c.connected = true;
                    put(q, kOfxImagePropData, 0, (void *)d.data());
                    put(q, kOfxImagePropRowBytes, 0, int((w * n + 3) * 4));
                    const int box[4] = {0, 0, w, h};
                    for (int i = 0; i < 4; i++) put(q, kOfxImagePropBounds, i, box[i]), put(q, kOfxImagePropRegionOfDefinition, i, box[i]);
                    put(q, kOfxImageEffectPropComponents, 0, (const char *)(resolve ? kOfxImageComponentNone : n == 4 ? kOfxImageComponentRGBA : n == 3 ? kOfxImageComponentRGB : kOfxImageComponentAlpha));
                    put(q, kOfxImageEffectPropPixelDepth, 0, (const char *)kOfxBitDepthFloat);
                };
                fill(fxi.clips[kOfxImageEffectOutputClipName], dst);
                fill(fxi.clips[kOfxImageEffectSimpleSourceClipName], src);
                std::vector<std::thread> threads;
                std::vector<OfxStatus> status(size_t((h + tile - 1) / tile) * ((w + tile - 1) / tile));
                size_t k = 0;
                for (int y = 0; y < h; y += tile)
                    for (int x = 0; x < w; x += tile, k++)
                        threads.emplace_back([&, x, y, k] {
                            Props t = in;
                            const int box[4] = {x, y, std::min(w, x + tile), std::min(h, y + tile)};
                            for (int i = 0; i < 4; i++) put((OfxPropertySetHandle)&t, kOfxImageEffectPropRenderWindow, i, box[i]);
                            status[k] = call(kOfxImageEffectActionRender, &t);
                        });
                for (auto &t : threads) t.join();
                std::ofstream(a[1], std::ios::binary).write((char *)dst.data(), dst.size() * 4);
                std::cout << *std::max_element(status.begin(), status.end()) << '\t' << rod[2] << '\t' << rod[3];
            }
        } catch (const std::exception &e) {
            std::cout << "error: " << e.what();
        }
        std::cout << std::endl;
    }
}
