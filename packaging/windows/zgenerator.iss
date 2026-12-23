; SPDX-FileCopyrightText: 2026 Hector Capossiello
; SPDX-License-Identifier: AGPL-3.0-only
; Installer for Windows. Built by build.sh, which defines Version, Numbers and Stage.

[Setup]
AppId={{6D5E9E0B-6B1F-4C39-9C0E-5A0C0F6E3D51}
AppName=zgenerator
AppVersion={#Version}
VersionInfoVersion={#Numbers}
AppPublisher=Hector Capossiello
AppPublisherURL=https://github.com/c4p0/zgenerator
AppSupportURL=https://github.com/c4p0/zgenerator/issues
DefaultDirName={localappdata}\Programs\zgenerator
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.17763
LicenseFile={#Stage}\LICENSE
SetupIconFile={#Stage}\zgenerator.ico
UninstallDisplayIcon={app}\zgenerator.ico
OutputBaseFilename=zgenerator_{#Version}_windows_x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
CloseApplications=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[CustomMessages]
en.Path=Add zgen to the PATH, to use it in any terminal
es.Path=Añadir zgen al PATH, para usarlo en cualquier terminal
en.Desktop=Create a desktop icon
es.Desktop=Crear un icono en el escritorio
en.Open=Open zgenerator (the first time it downloads about 4 GB)
es.Open=Abrir zgenerator (la primera vez descarga unos 4 GB)

[Tasks]
Name: "path"; Description: "{cm:Path}"
Name: "desktop"; Description: "{cm:Desktop}"; Flags: unchecked

[InstallDelete]
; Files of an older version that no longer exist must not remain.
Type: filesandordirs; Name: "{app}\src"
Type: filesandordirs; Name: "{app}\nuke"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\zgenerator"; Filename: "{app}\bin\zgen-gui.exe"; IconFilename: "{app}\zgenerator.ico"
Name: "{autodesktop}\zgenerator"; Filename: "{app}\bin\zgen-gui.exe"; IconFilename: "{app}\zgenerator.ico"; Tasks: desktop

[Run]
; Through Explorer: what Setup starts inherits its protection against links (RedirectionGuard), and uv
; could not install Python.
Filename: "{win}\explorer.exe"; Parameters: """{app}\bin\zgen-gui.exe"""; Description: "{cm:Open}"; Flags: postinstall nowait skipifsilent unchecked

[UninstallRun]
Filename: "{app}\bin\zgen-setup.exe"; Parameters: "--remove"; Flags: runhidden; RunOnceId: "environment"

[Code]
function Without(List, Folder: String): String;
var
  Item: String;
  I: Integer;
begin
  Result := '';
  List := List + ';';
  while List <> '' do begin
    I := Pos(';', List);
    Item := Copy(List, 1, I - 1);
    Delete(List, 1, I);
    if (Item <> '') and (CompareText(RemoveBackslash(Item), Folder) <> 0) then begin
      if Result <> '' then Result := Result + ';';
      Result := Result + Item;
    end;
  end;
end;

procedure SetPath(Add: Boolean);
var
  Old, New: String;
begin
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', Old) then Old := '';
  New := Without(Old, ExpandConstant('{app}\bin'));
  if Add then begin
    if New <> '' then New := New + ';';
    New := New + ExpandConstant('{app}\bin');
  end;
  if New <> Old then RegWriteExpandStringValue(HKCU, 'Environment', 'Path', New);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then SetPath(WizardIsTaskSelected('path'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then SetPath(False);
end;
