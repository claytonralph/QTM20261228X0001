; VTM Labs Q1 Windows installer, packaging revision B18.
; Compile only after the standalone application smoke test passed.
#define AppName "Q1 Acoustic Studio"
#define AppExe "Q1-Acoustic-Studio.exe"
#define BuildVersion "0.3.2.18"
[Setup]
AppId={{BA862F5C-7278-40B4-8DAA-B56EE23E0E7A}
AppName={#AppName}
AppVersion=0.3.2-dev18+recovery.1 (B18)
AppPublisher=VTM Labs
VersionInfoVersion={#BuildVersion}
VersionInfoDescription=VTM Labs EVA-GENESIS QUANTUM Q1 Acoustic Studio Setup
DefaultDirName={localappdata}\Programs\VTM Labs\Q1 Acoustic Studio
DefaultGroupName=VTM Labs\Q1 Acoustic Studio
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
OutputDir=..\windows-release
OutputBaseFilename=Q1-Acoustic-Studio-Setup-x64
UninstallDisplayIcon={app}\{#AppExe}
CloseApplications=no
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\windows-build\Q1-Acoustic-Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Q1 Acoustic Studio"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"
Name: "{userdesktop}\Q1 Acoustic Studio"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Open Q1 Acoustic Studio"; Flags: nowait postinstall skipifsilent
