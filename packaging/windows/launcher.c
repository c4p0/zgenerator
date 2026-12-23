// SPDX-FileCopyrightText: 2026 Hector Capossiello
// SPDX-License-Identifier: AGPL-3.0-only
//
// Installed as zgen, zgen-gui, zgen-view, zgen-queue and zgen-setup (.exe). PyTorch and CUDA do not fit
// in the installer, so each user gets their own Python environment, with the exact versions of uv.lock,
// on first use. It does the same as packaging/deb/launcher.sh.
//
//   APP\bin\zgen*.exe  this program       APP\tools  uv, ffmpeg and ffprobe
//   APP\src            the Python code    APP\deps.sha256  identifies the versions of uv.lock

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#define SIZE 32768
#define NEED_GB 12

static wchar_t app[SIZE], data[SIZE], name[MAX_PATH];

static void join(wchar_t *out, const wchar_t *folder, const wchar_t *file) {
    _snwprintf(out, SIZE - 1, L"%ls\\%ls", folder, file);
    out[SIZE - 1] = 0;
}

static int exists(const wchar_t *path) { return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES; }

static void say(const wchar_t *text) {
    HANDLE out = GetStdHandle(STD_ERROR_HANDLE);
    DWORD n;
    if (WriteConsoleW(out, text, (DWORD)wcslen(text), &n, NULL)) return;
    char bytes[4096];
    int len = WideCharToMultiByte(CP_UTF8, 0, text, -1, bytes, sizeof bytes, NULL, NULL);
    if (len > 1) WriteFile(out, bytes, len - 1, &n, NULL);
}

static BOOL WINAPI ignore(DWORD event) {
    // Ctrl+C also reaches the child, which ends by itself: this waits for it.
    return event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT;
}

// Without a console nobody would see why the window does not open: the errors go to a file.
static int log_errors(wchar_t *path) {
    HANDLE now = GetStdHandle(STD_ERROR_HANDLE);
    if (now && now != INVALID_HANDLE_VALUE) return 0;
    join(path, data, L"gui.log");
    HANDLE file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return 0;
    SetStdHandle(STD_OUTPUT_HANDLE, file);
    SetStdHandle(STD_ERROR_HANDLE, file);
    return 1;
}

// Runs a command and waits. The child cannot outlive this process.
static int run(wchar_t *command, const wchar_t *folder) {
    STARTUPINFOW start = {0};
    PROCESS_INFORMATION p;
    start.cb = sizeof start;
    start.dwFlags = STARTF_USESTDHANDLES;
    DWORD which[] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
    HANDLE *handles[] = {&start.hStdInput, &start.hStdOutput, &start.hStdError};
    for (int i = 0; i < 3; i++) {
        *handles[i] = GetStdHandle(which[i]);
        if (*handles[i]) SetHandleInformation(*handles[i], HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    }
    HANDLE job = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {0};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits);
    if (!CreateProcessW(NULL, command, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, folder, &start, &p)) {
        say(L"Error: could not start: ");
        say(command);
        say(L"\n");
        return 1;
    }
    AssignProcessToJobObject(job, p.hProcess);
    ResumeThread(p.hThread);
    WaitForSingleObject(p.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(p.hProcess, &code);
    CloseHandle(p.hThread);
    CloseHandle(p.hProcess);
    return (int)code;
}

static int read_stamp(const wchar_t *folder, const wchar_t *file, char out[65]) {
    wchar_t path[SIZE];
    join(path, folder, file);
    FILE *f = _wfopen(path, L"rb");
    if (!f) return 0;
    size_t n = fread(out, 1, 64, f);
    fclose(f);
    out[n] = 0;
    return n == 64;
}

static int ready(void) {
    char mine[65], theirs[65];
    wchar_t python[SIZE];
    join(python, data, L"venv\\Scripts\\python.exe");
    return exists(python) && read_stamp(data, L"lock.sha256", mine) && read_stamp(app, L"deps.sha256", theirs) &&
           !strcmp(mine, theirs);
}

static void remove_tree(const wchar_t *file) {
    wchar_t path[SIZE], command[SIZE];
    join(path, data, file);
    if (!exists(path)) return;
    _snwprintf(command, SIZE - 1, L"cmd.exe /d /c rmdir /s /q \"%ls\"", path);
    run(command, NULL);
}

static void set(const wchar_t *variable, const wchar_t *file) {
    wchar_t path[SIZE];
    join(path, data, file);
    SetEnvironmentVariableW(variable, path);
}

static int install(void) {
    wchar_t path[SIZE], command[SIZE], text[SIZE];
    ULARGE_INTEGER free_bytes;
    if (GetDiskFreeSpaceExW(data, &free_bytes, NULL, NULL) && free_bytes.QuadPart >> 30 < NEED_GB) {
        _snwprintf(text, SIZE - 1, L"Error: %d GB of free space are needed in %ls, and there are %llu\n", NEED_GB,
                   data, free_bytes.QuadPart >> 30);
        say(text);
        return 1;
    }
    join(path, data, L"setup.lock");
    HANDLE lock = CreateFileW(path, GENERIC_WRITE, 0, NULL, OPEN_ALWAYS, FILE_FLAG_DELETE_ON_CLOSE, NULL);
    if (lock == INVALID_HANDLE_VALUE) {
        say(L"Error: another zgen-setup is already running\n");
        return 1;
    }
    join(path, data, L"lock.sha256");
    DeleteFileW(path);
    // The cache is kept if this fails, so running it again does not download everything twice.
    set(L"UV_CACHE_DIR", L"cache");
    set(L"UV_PYTHON_INSTALL_DIR", L"python");
    set(L"UV_PROJECT_ENVIRONMENT", L"venv");
    SetEnvironmentVariableW(L"UV_NO_CONFIG", L"1");
    SetEnvironmentVariableW(L"UV_PYTHON_PREFERENCE", L"only-managed");
    SetEnvironmentVariableW(L"UV_PYTHON_INSTALL_BIN", L"0");
    SetEnvironmentVariableW(L"UV_PYTHON_INSTALL_REGISTRY", L"0");
    SetEnvironmentVariableW(L"VIRTUAL_ENV", NULL);
    _snwprintf(command, SIZE - 1,
               L"\"%ls\\tools\\uv.exe\" sync --project \"%ls\" --frozen --no-dev --no-install-project --python 3.12",
               app, app);
    if (run(command, NULL)) {
        say(L"Error: the installation failed. Run zgen-setup again to continue\n");
        return 1;
    }
    join(path, data, L"venv\\Lib\\site-packages\\zgenerator.pth");
    // Python reads .pth files as UTF-8, and before 3.13 it falls back to the code page.
    FILE *f = _wfopen(path, L"wb");
    if (!f) return 1;
    _snwprintf(text, SIZE - 1, L"%ls\\src\n", app);
    char bytes[SIZE];
    int n = WideCharToMultiByte(CP_UTF8, 0, text, -1, bytes, sizeof bytes, NULL, NULL);
    fwrite(bytes, 1, n - 1, f);
    fclose(f);
    char stamp[65];
    if (!read_stamp(app, L"deps.sha256", stamp)) return 1;
    join(path, data, L"lock.sha256");
    if (!(f = _wfopen(path, L"wb"))) return 1;
    fwrite(stamp, 1, 64, f);
    fclose(f);
    remove_tree(L"cache");
    // The first start takes about a minute, while Windows checks the new files: better here than with no window.
    say(L"Preparing the first start...\n");
    set(L"PYTHONPYCACHEPREFIX", L"pycache");
    _snwprintf(command, SIZE - 1, L"\"%ls\\venv\\Scripts\\python.exe\" -c \"import zgenerator.gui\"", data);
    if (run(command, NULL)) say(L"Warning: zgenerator is installed, but it could not be loaded\n");
    CloseHandle(lock);
    say(L"zgenerator is ready.\n");
    return 0;
}

// The folder where all the hosts look for OpenFX plugins needs an administrator.
static int plugin(const wchar_t *option) {
    wchar_t self[SIZE], plugins[MAX_PATH], from[SIZE], to[SIZE], old[SIZE];
    if (!IsUserAnAdmin()) {
        GetModuleFileNameW(NULL, self, SIZE);
        SHELLEXECUTEINFOW e = {0};
        e.cbSize = sizeof e;
        e.fMask = SEE_MASK_NOCLOSEPROCESS;
        e.lpVerb = L"runas";
        e.lpFile = self;
        e.lpParameters = option;
        e.nShow = SW_HIDE;
        DWORD code = 1;
        if (ShellExecuteExW(&e) && e.hProcess) {
            WaitForSingleObject(e.hProcess, INFINITE);
            GetExitCodeProcess(e.hProcess, &code);
            CloseHandle(e.hProcess);
        }
        say(code ? L"Error: the OpenFX plugin was not changed\n" : L"Done. Restart the programs that use OpenFX plugins\n");
        return code != 0;
    }
    if (FAILED(SHGetFolderPathW(NULL, CSIDL_PROGRAM_FILES_COMMON, NULL, 0, plugins))) return 1;
    // One level at a time. ZGen.ofx.bundle is only ours; the ones above are shared.
    const wchar_t *folders[] = {L"\\OFX", L"\\Plugins", L"\\ZGen.ofx.bundle", L"\\Contents", L"\\Win64"};
    _snwprintf(to, SIZE - 1, L"%ls", plugins);
    int remove = !wcscmp(option, L"--remove-ofx");
    for (int i = 0; i < 5; i++) {
        wcscat(to, folders[i]);
        if (!remove) CreateDirectoryW(to, NULL);
    }
    join(from, app, L"ofx\\ZGen.ofx.bundle\\Contents\\Win64\\ZGen.ofx");
    join(self, to, L"ZGen.ofx");
    join(old, to, L"ZGen.ofx.old");
    DeleteFileW(old);
    if (!DeleteFileW(self) && exists(self)) {  // in use by a host: it can be renamed, and goes away on restart
        if (!MoveFileExW(self, old, MOVEFILE_REPLACE_EXISTING)) return 1;
        MoveFileExW(old, NULL, MOVEFILE_DELAY_UNTIL_REBOOT);
    }
    if (!remove) return !CopyFileW(from, self, FALSE);
    for (int i = 0; i < 3; i++) {
        RemoveDirectoryW(to);
        *wcsrchr(to, L'\\') = 0;
    }
    return 0;
}

static int setup(int ask) {
    wchar_t text[SIZE];
    if (ready()) {
        _snwprintf(text, SIZE - 1, L"zgenerator is already set up in %ls\n", data);
        say(text);
        return 0;
    }
    CreateDirectoryW(data, NULL);
    _snwprintf(text, SIZE - 1,
               L"zgenerator needs PyTorch, CUDA and other libraries. They will be installed only for your\n"
               L"user, in %ls\n  To download: about 4 GB. On disk: 8 GB\n",
               data);
    say(text);
    if (ask) {
        say(L"Continue? [Y/n] ");
        wchar_t answer[16] = L"n";
        if (!fgetws(answer, 16, stdin) || !wcschr(L"yY\n\r", answer[0])) {
            say(L"Cancelled.\n");
            RemoveDirectoryW(data);
            return 1;
        }
    }
    return install();
}

// What follows the name of the program, exactly as it was typed.
static const wchar_t *arguments(void) {
    const wchar_t *c = GetCommandLineW();
    if (*c == L'"') {
        for (c++; *c && *c != L'"'; c++) {}
        if (*c) c++;
    } else {
        while (*c && *c != L' ' && *c != L'\t') c++;
    }
    while (*c == L' ' || *c == L'\t') c++;
    return c;
}

static int start(const wchar_t *file, const wchar_t *args, DWORD flags) {
    wchar_t command[SIZE];
    STARTUPINFOW s = {0};
    PROCESS_INFORMATION p;
    s.cb = sizeof s;
    _snwprintf(command, SIZE - 1, L"\"%ls\\bin\\%ls\" %ls", app, file, args);
    command[SIZE - 1] = 0;
    if (!CreateProcessW(NULL, command, NULL, NULL, FALSE, flags, NULL, NULL, &s, &p)) return 1;
    CloseHandle(p.hThread);
    CloseHandle(p.hProcess);
    return 0;
}

static int launch(void) {
    static wchar_t text[SIZE], path[SIZE];
    GetModuleFileNameW(NULL, app, SIZE);
    wchar_t *bar = wcsrchr(app, L'\\');
    wcsncpy(name, bar + 1, MAX_PATH - 1);
    *bar = 0;
    *wcsrchr(app, L'\\') = 0;  // without \bin
    if (wcsrchr(name, L'.')) *wcsrchr(name, L'.') = 0;
    _wcslwr(name);

    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", path, SIZE);
    if (!n || n >= SIZE) {
        say(L"Error: LOCALAPPDATA is not set\n");
        return 1;
    }
    join(data, path, L"zgenerator");
    SetConsoleCtrlHandler(ignore, TRUE);
    const wchar_t *args = arguments();
    SetDllDirectoryW(NULL);  // inherited: the libraries of a host, such as Resolve, are not for Python
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONHOME", NULL);

    if (!wcscmp(name, L"zgen-setup")) {
        if (!wcsncmp(args, L"--remove", 8)) {
            const wchar_t *files[] = {L"venv", L"python", L"cache", L"pycache"};
            for (int i = 0; i < 4; i++) remove_tree(files[i]);
            join(path, data, L"lock.sha256");
            DeleteFileW(path);
            join(path, data, L"gui.log");
            DeleteFileW(path);
            RemoveDirectoryW(data);
            say(L"Removed. The downloaded models and your queue are not touched.\n");
            return 0;
        }
        if (!wcsncmp(args, L"--gui", 5)) {  // in its own console, opened by zgen-gui
            for (args += 5; *args == L' '; args++) {}
            if (!setup(1)) return start(L"zgen-gui.exe", args, 0);
            say(L"Press Enter to close ");
            fgetws(path, 16, stdin);
            return 1;
        }
        if (!wcscmp(args, L"--ofx") || !wcscmp(args, L"--remove-ofx")) return plugin(args);
        if (*args && wcsncmp(args, L"--yes", 5)) {
            say(L"usage: zgen-setup [--yes | --remove | --ofx | --remove-ofx]\n");
            return 2;
        }
        return setup(!*args);
    }
    int gui = !wcscmp(name, L"zgen-gui");
    if (!ready()) {
        if (gui) {
            _snwprintf(text, SIZE - 1, L"--gui %ls", args);
            return start(L"zgen-setup.exe", text, CREATE_NEW_CONSOLE);
        }
        say(L"Error: zgenerator is not set up yet. Run 'zgen-setup' in a terminal\n");
        return 1;
    }

    static wchar_t value[2 * SIZE];
    n = GetEnvironmentVariableW(L"PATH", path, SIZE);
    if (n >= SIZE) n = 0;
    path[n] = 0;
    _snwprintf(value, 2 * SIZE - 1, L"%ls\\tools;%ls", app, path);
    SetEnvironmentVariableW(L"PATH", value);
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    set(L"PYTHONPYCACHEPREFIX", L"pycache");
    const wchar_t *module = gui                                ? L"gui"
                            : !wcscmp(name, L"zgen-view")  ? L"viewer"
                            : !wcscmp(name, L"zgen-queue") ? L"jobs"
                                                           : L"cli";
    _snwprintf(text, SIZE - 1, L"\"%ls\\venv\\Scripts\\%ls\" -m zgenerator.%ls %ls", data,
               gui ? L"pythonw.exe" : L"python.exe", module, args);
    int logged = gui && log_errors(path);
    int code = run(text, NULL);
    if (code && logged) {
        _snwprintf(text, SIZE - 1, L"zgenerator closed because of an error. The details are in:\n%ls", path);
        MessageBoxW(NULL, text, L"zgenerator", MB_ICONERROR);
    }
    return code;
}

#ifdef WINDOW
int WINAPI wWinMain(HINSTANCE a, HINSTANCE b, PWSTR c, int d) {
    (void)a, (void)b, (void)c, (void)d;
    return launch();
}
#else
int wmain(void) { return launch(); }
#endif
