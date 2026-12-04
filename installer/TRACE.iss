#ifndef Payload
  #error Payload must point to the prepared standalone application
#endif
#ifndef Output
  #define Output "..\releases"
#endif
#define AppVersion "1.0.2026.1120"

[Setup]
AppId={{04C3D569-B629-4E18-96EC-4377B9EC6210}
AppName=TRACE
AppVersion={#AppVersion}
AppVerName=TRACE 1.0
AppPublisher=TRACE Project
DefaultDirName={localappdata}\Programs\TRACE
DefaultGroupName=TRACE
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
WizardSizePercent=110
DisableProgramGroupPage=yes
DisableWelcomePage=no
SetupIconFile={#Payload}\TRACE.ico
UninstallDisplayIcon={app}\TRACE.exe
OutputDir={#Output}
OutputBaseFilename=TRACE-Setup
Compression=lzma2/fast
SolidCompression=yes
DiskSpanning=no
LZMANumBlockThreads=2
LZMADictionarySize=32768
CloseApplications=no
RestartApplications=no
AppMutex=Local\TRACE.Desktop.v1
Uninstallable=not IsQa
CreateUninstallRegKey=not IsQa
UsePreviousAppDir=yes
InfoBeforeFile={#Payload}\INSTALL-NOTES.txt

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык TRACE на рабочем столе"; GroupDescription: "Ярлыки:"; Check: not IsQa

[Files]
Source: "{#Payload}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userdesktop}\TRACE"; Filename: "{app}\TRACE.exe"; WorkingDir: "{app}"; Tasks: desktopicon; Check: not IsQa
Name: "{userprograms}\TRACE\TRACE"; Filename: "{app}\TRACE.exe"; WorkingDir: "{app}"; Check: not IsQa
Name: "{userprograms}\TRACE\Удалить TRACE"; Filename: "{uninstallexe}"; Check: not IsQa

[Run]
Filename: "{app}\TRACE.exe"; Description: "Открыть TRACE"; Flags: nowait postinstall skipifsilent unchecked; Check: not IsQa

[Code]
function IsQa: Boolean;
begin
  Result := ExpandConstant('{param:QA|0}') = '1';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep = ssPostInstall then begin
    WizardForm.StatusLabel.Caption := 'Проверяем комплект моделей и окружение…';
    if not Exec(ExpandConstant('{app}\runtime\python.exe'),
      '-B "' + ExpandConstant('{app}\trace_desktop.py') + '" --check',
      ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) then
      RaiseException('Не удалось проверить установленный Python.');
    if Code <> 0 then
      RaiseException('Проверка TRACE завершилась с ошибкой. Переустановите полный комплект. Код: ' + IntToStr(Code));
  end;
end;
