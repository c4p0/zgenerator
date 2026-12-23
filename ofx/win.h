// SPDX-FileCopyrightText: 2026 Hector Capossiello
// SPDX-License-Identifier: AGPL-3.0-only
//
// What the plugin needs from Windows. The hosts give and take UTF-8; the system wants UTF-16.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cwchar>

inline std::wstring wide(const std::string &s) {
    std::wstring w(size_t(MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0)), 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), int(w.size()));
    return w;
}

inline std::string narrow(const std::wstring &w) {
    std::string s(size_t(WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr)), 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), int(s.size()), nullptr, nullptr);
    return s;
}

// With '/', which Windows also takes, and without the quotes of "Copy as path".
inline std::string clean_path(std::string p) {
    if (p.size() > 1 && p.front() == '"' && p.back() == '"') p = p.substr(1, p.size() - 2);
    std::replace(p.begin(), p.end(), '\\', '/');
    return p;
}

inline bool is_absolute(const std::string &p) {
    return (p.size() > 2 && p[1] == ':' && p[2] == '/') || (p.size() > 2 && p[0] == '/' && p[1] == '/');
}

inline bool exists(const std::string &p) { return GetFileAttributesW(wide(p).c_str()) != INVALID_FILE_ATTRIBUTES; }

inline bool file_info(const std::string &p, int64_t &mtime, int64_t &size) {
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(wide(p).c_str(), GetFileExInfoStandard, &d)) return false;
    mtime = int64_t(d.ftLastWriteTime.dwHighDateTime) << 32 | d.ftLastWriteTime.dwLowDateTime;
    size = int64_t(d.nFileSizeHigh) << 32 | d.nFileSizeLow;
    return true;
}

inline std::string variable(const char *name) {
    const wchar_t *v = _wgetenv(wide(name).c_str());
    return v ? narrow(v) : "";
}

// Where the installer put the commands.
inline std::string installed_folder() {
    wchar_t folder[1024];
    DWORD size = sizeof folder;
    const wchar_t *key = L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\{6D5E9E0B-6B1F-4C39-9C0E-5A0C0F6E3D51}_is1";
    if (RegGetValueW(HKEY_CURRENT_USER, key, L"InstallLocation", RRF_RT_REG_SZ, nullptr, folder, &size) == ERROR_SUCCESS) {
        std::string p = clean_path(narrow(folder));
        if (!p.empty()) return p + (p.back() == '/' ? "bin" : "/bin");
    }
    return clean_path(variable("LOCALAPPDATA")) + "/Programs/zgenerator/bin";
}

// Quoted as the C library of the other side undoes it.
inline std::wstring quoted(const std::string &argument) {
    std::wstring s = L"\"";
    size_t slashes = 0;
    for (wchar_t c : wide(argument)) {
        if (c == L'"') s.append(slashes + 1, L'\\');
        slashes = c == L'\\' ? slashes + 1 : 0;
        s += c;
    }
    return s.append(slashes, L'\\') + L'"';
}

// Without the host's Python and OCIO config, which would break zgen's.
inline std::wstring environment(const std::wstring &added) {
    std::wstring block;
    wchar_t *all = GetEnvironmentStringsW();
    for (const wchar_t *e = all; *e; e += std::wcslen(e) + 1) {
        const std::wstring v = e;
        const std::wstring name = v.substr(0, v.find(L'=', 1));
        auto is = [&](const wchar_t *other) { return !_wcsicmp(name.c_str(), other); };
        if (is(L"PYTHONHOME") || is(L"PYTHONPATH") || is(L"ZGEN_STOP") || is(L"ZGEN_PARENT")) continue;
        if (is(L"OCIO") && clean_path(narrow(v)).find("/Resources/OpenColorIO-Configs/") != std::string::npos) continue;
        block += v + L'\0';
    }
    FreeEnvironmentStringsW(all);
    return block + added + L'\0' + L'\0';
}

struct Handle {
    HANDLE h = nullptr;
    ~Handle() { close(); }
    void close() {
        if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = nullptr;
    }
};

// Runs it and waits. tick(output so far) returns false to cancel. Returns the exit code, -1 if cancelled.
template <class F> int run(const std::string &exe, const std::vector<std::string> &args, std::string &out, F tick) {
    auto fail = [&](const std::string &what) {
        const DWORD code = GetLastError();
        wchar_t text[512] = L"";
        FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, text, 512, nullptr);
        std::string s = narrow(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        throw std::runtime_error(what + ": " + s);
    };
    SECURITY_ATTRIBUTES inherit = {sizeof inherit, nullptr, TRUE};
    Handle from, to, null, stop, process, thread;
    if (!CreatePipe(&from.h, &to.h, &inherit, 0)) fail("Could not create a pipe");
    SetHandleInformation(from.h, HANDLE_FLAG_INHERIT, 0);
    null.h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);
    // zgen saves what is done and ends when this event is set: see system.py.
    static int count = 0;
    const std::wstring name = L"Local\\zgenerator-ofx-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                              std::to_wstring(GetTickCount64()) + L"-" + std::to_wstring(++count);
    stop.h = CreateEventW(nullptr, TRUE, FALSE, name.c_str());
    if (!stop.h) fail("Could not create an event");

    // Only these handles: the host has many others, and may be starting other programs.
    HANDLE shared[] = {to.h, null.h};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> memory(size);
    STARTUPINFOEXW start = {};
    start.StartupInfo.cb = sizeof start;
    start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    start.StartupInfo.hStdInput = null.h;
    start.StartupInfo.hStdOutput = start.StartupInfo.hStdError = to.h;
    start.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(memory.data());
    if (!InitializeProcThreadAttributeList(start.lpAttributeList, 1, 0, &size) ||
        !UpdateProcThreadAttribute(start.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, shared, sizeof shared, nullptr, nullptr))
        fail("Could not start " + exe);
    std::wstring line = quoted(exe), env = environment(L"ZGEN_STOP=" + name);
    for (const auto &a : args) line += L" " + quoted(a);
    PROCESS_INFORMATION p = {};
    const BOOL ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
                                   env.data(), nullptr, &start.StartupInfo, &p);
    if (!ok) fail("Could not start " + exe);
    process.h = p.hProcess, thread.h = p.hThread;
    DeleteProcThreadAttributeList(start.lpAttributeList);
    to.close();

    bool cancelled = false;
    auto last = std::chrono::steady_clock::now();
    for (;;) {
        DWORD waiting = 0, got = 0;
        if (!PeekNamedPipe(from.h, nullptr, 0, nullptr, &waiting, nullptr)) break;  // closed: it has ended
        if (waiting) {
            char buf[4096];
            if (!ReadFile(from.h, buf, sizeof buf, &got, nullptr)) break;
            out.append(buf, got);
            if (out.size() > 32768) out.erase(0, out.size() - 16384);
        } else {
            Sleep(20);
        }
        const auto now = std::chrono::steady_clock::now();
        if (!cancelled && now - last > std::chrono::milliseconds(100)) {
            last = now;
            if (!tick(out)) {
                cancelled = true;
                SetEvent(stop.h);
            }
        }
    }
    DWORD code = 1;
    WaitForSingleObject(process.h, INFINITE);
    GetExitCodeProcess(process.h, &code);
    return cancelled ? -1 : int(code & 0x7fffffff);
}
