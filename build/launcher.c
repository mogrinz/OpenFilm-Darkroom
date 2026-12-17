#define UNICODE
#define _UNICODE
#include <windows.h>
#include <wchar.h>

static wchar_t base[32768], exe[32768], cmd[32768];
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE prev, PWSTR args, int show) {
    DWORD n=GetModuleFileNameW(NULL,base,32768);
    if (!n || n>=16000 || !wcsrchr(base,L'\\')) goto error;
    *wcsrchr(base,L'\\')=0;
    swprintf(exe,32768,L"%ls\\runtime\\pythonw.exe",base);
    swprintf(cmd,32768,L"\"%ls\" -I -B \"%ls\\OpenFilmDarkroom.py\"",exe,base);
    SetEnvironmentVariableW(L"TCL_LIBRARY",NULL);
    SetEnvironmentVariableW(L"TK_LIBRARY",NULL);
    STARTUPINFOW si={0};
    PROCESS_INFORMATION pi={0};
    si.cb=sizeof(si);
    if (!CreateProcessW(exe,cmd,NULL,NULL,FALSE,0,NULL,base,&si,&pi)) goto error;
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess,INFINITE);
    DWORD code=1;
    GetExitCodeProcess(pi.hProcess,&code);
    CloseHandle(pi.hProcess);
    if (!code) return 0;
error:
    MessageBoxW(NULL,L"Darkroom could not start or stopped unexpectedly. Extract the entire ZIP to a local folder. See README.txt for troubleshooting.",L"OpenFilm Darkroom",MB_ICONERROR|MB_OK);
    return 1;
}
