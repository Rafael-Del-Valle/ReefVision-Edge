// Copyright (C) 2026 Rafael Del Valle. SPDX-License-Identifier: AGPL-3.0-only
using System;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Diagnostics;
using System.Reflection;
using System.Linq;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Drawing;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("@TITLE@ Research Preview")]
[assembly: AssemblyCompany("Rafael Del Valle")]
[assembly: AssemblyProduct("@TITLE@")]
[assembly: AssemblyCopyright("Copyright (C) 2026 Rafael Del Valle")]
[assembly: AssemblyVersion("@VER@.1")]

internal class Setup {
    const string Title="@TITLE@", Slug="@SLUG@", Version="@VER@", Desktop="@EXE@";
    const string Key=@"Software\Microsoft\Windows\CurrentVersion\Uninstall\@SLUG@-RP1";
    const string PythonUrl="@PYURL@", PythonHash="@PYHASH@", PythonName="@PYNAME@";
    const string WebUrl="https://developer.microsoft.com/en-us/microsoft-edge/webview2/";
    const string VcUrl="https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist";
    static readonly string Self=Assembly.GetExecutingAssembly().Location;
    static readonly string[] Args=Environment.GetCommandLineArgs().Skip(1).ToArray();
    static string Root, Media, LogFile;
    static bool Quiet, Busy;
    static Form window;
    static Label status;
    static readonly object gate=new object();

    [DllImport("nvcuda.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern int cuInit(uint flags);
    [DllImport("nvcuda.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern int cuDeviceGetCount(out int n);
    [DllImport("nvcuda.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern int cuDriverGetVersion(out int v);
    [DllImport("kernel32.dll",SetLastError=true)]
    static extern bool SetDefaultDllDirectories(uint flags);
    static int Driver() {
        try {
            int n,v;
            if (cuInit(0)==0 && cuDeviceGetCount(out n)==0 && n>0 && cuDriverGetVersion(out v)==0) return v;
        } catch (DllNotFoundException) {} catch (EntryPointNotFoundException) {}
        return 0;
    }
    static bool WebView(){
        foreach(string path in new[]{@"HKEY_LOCAL_MACHINE\SOFTWARE\WOW6432Node\",@"HKEY_CURRENT_USER\Software\"}){
            string pv=Registry.GetValue(path+@"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}","pv",null) as string;
            if(!String.IsNullOrEmpty(pv) && pv!="0.0.0.0") return true;
        }
        return false;
    }
    static bool VC(){
        return new[]{"msvcp140.dll","vcruntime140.dll","vcruntime140_1.dll"}.All(s=>File.Exists(Path.Combine(Environment.SystemDirectory,s)));
    }
    static string Option(string key){
        int i=Array.IndexOf(Args,key);
        if(i<0)return null;
        if(i==Args.Length-1 || Args[i+1].StartsWith("--")) throw new Exception("Specify "+key);
        return Args[i+1];
    }
    static string Registered(){
        using(var k=Registry.CurrentUser.OpenSubKey(Key))return k==null?null:k.GetValue("InstallLocation") as string;
    }
    static bool Same(string x,string y){return string.Equals(x,y,StringComparison.OrdinalIgnoreCase);}
    static string Join(string dir,string item){return Path.Combine(dir,item);}
    static string Q(string s){return "\""+s.TrimEnd('\\')+"\"";}
    static string Hash(string file){
        using(var sha=SHA256.Create())
        using(var fs=File.OpenRead(file))return BitConverter.ToString(sha.ComputeHash(fs)).Replace("-","").ToLowerInvariant();
    }
    static void Log(string s){
        if(String.IsNullOrWhiteSpace(s))return;
        lock(gate){ File.AppendAllText(LogFile,DateTime.UtcNow.ToString("o")+" "+s+Environment.NewLine); }
        if(!Quiet && status!=null && !status.IsDisposed) status.BeginInvoke((Action)(()=>status.Text=s));
    }
    static void Message(string s, bool error){
        if(!Quiet)MessageBox.Show(s,Title,MessageBoxButtons.OK,error?MessageBoxIcon.Error:MessageBoxIcon.Information);
    }
    static void Prerequisites(){
        if(!Environment.Is64BitOperatingSystem || !File.Exists(Join(Environment.SystemDirectory,"curl.exe")))throw new Exception("Windows 11 x64 with system curl is required.");
        if(!VC())throw new Exception("Install the Visual C++ v14 x64 runtime directly from Microsoft, then retry.");
        if(!WebView())throw new Exception("Install Microsoft WebView2 Evergreen, then retry.");
    }
    static int Run(string file,string arguments,string cwd,int minutes){
        var start=new ProcessStartInfo(file,arguments){UseShellExecute=false,WorkingDirectory=cwd,CreateNoWindow=true,RedirectStandardError=true,RedirectStandardOutput=true};
        start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
        start.EnvironmentVariables["PYTHONUTF8"]="1";
        start.EnvironmentVariables["YOLO_AUTOINSTALL"]="false";
        using(var process=new Process{StartInfo=start}){
            process.OutputDataReceived+=(o,e)=>Log(e.Data);
            process.ErrorDataReceived+=(o,e)=>Log(e.Data);
            process.Start();process.BeginOutputReadLine();process.BeginErrorReadLine();
            if(!process.WaitForExit(minutes*60000)){process.Kill();throw new TimeoutException("The prerequisite check timed out.");}
            process.WaitForExit();
            return process.ExitCode;
        }
    }
    static bool Probe(string folder,string profile){
        Log("Checking "+profile+" execution");
        var py=Join(Join(folder,profile),"python.exe");
        return File.Exists(py)&&Run(py,"-I -B "+Q(Join(folder,"probe.py"))+" "+profile,folder,4)==0;
    }
    static void Prepare(string folder,string profile,string cache){
        string python=Join(cache,PythonName);
        if(!File.Exists(python) && Media==null){
            Log("Getting embedded CPython from python.org");
            var curl=Join(Environment.SystemDirectory,"curl.exe");
            if(Run(curl,"-q -fsSL --retry 2 --proto =https --proto-redir =https -o "+Q(python)+" "+Q(PythonUrl),cache,10)!=0)
                throw new Exception("Python download failed. Check the internet connection.");
        }
        if(!File.Exists(python) || Hash(python)!=PythonHash)throw new Exception("CPython download missing or incorrect SHA-256.");
        string dir=Join(folder,profile);
        if(Directory.Exists(dir))throw new Exception("Environment already exists. No files were replaced.");
        ZipFile.ExtractToDirectory(python,dir);
        if(Run(Join(dir,"python.exe"),"-I -B "+Q(Join(folder,"runtime.py"))+" "+profile+" "+Q(cache)+(Media==null?" online":" offline"),folder,180)!=0)
            throw new Exception("Dependency setup failed. Check the setup log for the package name.");
        if(!Probe(folder,profile))throw new Exception("The "+profile+" functional check failed. See the setup log.");
    }
    static void Extract(string dest){
        using(var data=Assembly.GetExecutingAssembly().GetManifestResourceStream("preview.zip"))
        using(var zip=new ZipArchive(data,ZipArchiveMode.Read)){
            foreach(var f in zip.Entries){
                string path=Path.GetFullPath(Join(dest,f.FullName));
                if(!path.StartsWith(dest+"\\",StringComparison.OrdinalIgnoreCase))throw new IOException("Unexpected package path");
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                f.ExtractToFile(path);
            }
        }
    }
    static string Shortcut { get { return Join(Environment.GetFolderPath(Environment.SpecialFolder.Programs),Title+" Research Preview.lnk"); } }
    static void Register(){
        string manager=Join(Root,"Manage.exe");
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link=shell.CreateShortcut(Shortcut);
        link.TargetPath=manager;link.Arguments="--launch";link.WorkingDirectory=Root;
        link.IconLocation=Join(Root,Desktop)+",0";link.Save();
        using(var k=Registry.CurrentUser.CreateSubKey(Key)){
            k.SetValue("DisplayName",Title+" Research Preview");
            k.SetValue("DisplayVersion",Version+"-preview.1");
            k.SetValue("Publisher","Rafael Del Valle");
            k.SetValue("DisplayIcon",Join(Root,Desktop));
            k.SetValue("InstallLocation",Root);
            k.SetValue("UninstallString",Q(manager)+" --uninstall");
            k.SetValue("ModifyPath",Q(manager));
            k.SetValue("NoRepair",1,RegistryValueKind.DWord);
            k.SetValue("ShortcutHash",Hash(Shortcut));
        }
    }
    static void RefuseLinks(string p){
        if((File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)throw new IOException("Unexpected linked path "+p);
    }
    static void RemoveScratch(string folder){
        if(!Directory.Exists(folder))return;
        RefuseLinks(folder);
        foreach(var f in Directory.EnumerateFiles(folder)){RefuseLinks(f);File.Delete(f);}
        foreach(var d in Directory.EnumerateDirectories(folder))RemoveScratch(d);
        Directory.Delete(folder,false);
    }
    static void Inventory(string folder,string index){
        using(var writer=new StreamWriter(index,false,Encoding.UTF8)){
            foreach(var f in Directory.EnumerateFiles(folder,"*",SearchOption.AllDirectories)){
                if(!Same(f,index))writer.WriteLine(Hash(f)+"  "+f.Substring(folder.Length+1));
            }
        }
    }
    static void Install(bool cuda){
        Prerequisites();
        bool add=Registered()!=null;
        if(add && (!Same(Registered(),Root)||!cuda||!File.Exists(Join(Root,"files.sha256"))))throw new Exception("This preview is installed. Use its manager or uninstall it first.");
        if(add && Directory.Exists(Join(Root,"cuda")))throw new Exception("The GPU environment is already installed.");
        if(!add && (Directory.Exists(Root)||File.Exists(Root)||File.Exists(Shortcut)))throw new Exception("Select a new application folder. Existing files and shortcuts will not be replaced.");
        if(Root.Length>80 || Root.StartsWith(@"\\") || Root.Length<=3)throw new Exception("Choose a shorter, new local application folder.");
        string parent=Path.GetDirectoryName(Root);
        Directory.CreateDirectory(parent);
        if(new DriveInfo(Path.GetPathRoot(Root)).AvailableFreeSpace < (cuda?@GPUGB@L:@CPUGB@L)*1073741824L)
            throw new Exception("Insufficient free space on the installation drive.");
        string tmp=Join(parent,"rv-"+Guid.NewGuid().ToString("N").Substring(0,12));
        Directory.CreateDirectory(tmp);
        var cache=Media??Join(tmp,"downloads");
        string folder=Join(tmp,"product");
        try{
            if(Media==null)Directory.CreateDirectory(cache);
            if(!Directory.Exists(cache))throw new Exception("Offline media directory missing.");
            Log("Preparing "+Title+". No global Python installation is used.");
            Extract(folder);
            if(!add){
                File.Copy(Self,Join(folder,"Manage.exe"));
                if(File.Exists(Join(folder,"converter.json")))Prepare(folder,"converter",cache);
                Prepare(folder,"cpu",cache);
            }
            string warning=null;
            if(cuda){
                try {
                    if(Driver()==0)throw new Exception("No functioning NVIDIA driver and device were detected.");
                    Prepare(folder,"cuda",cache);
                } catch(Exception ex){
                    if(add)throw;
                    warning=ex.Message+" CPU operation remains available.";
                    Log(warning);RemoveScratch(Join(folder,"cuda"));
                }
            }
            Log("Recording installed file checksums");
            if(add){
                Inventory(Join(folder,"cuda"),Join(folder,"cuda.sha256"));
                File.Move(Join(folder,"cuda.sha256"),Join(Root,"cuda.sha256"));
                try { Directory.Move(Join(folder,"cuda"),Join(Root,"cuda")); }
                catch { File.Delete(Join(Root,"cuda.sha256"));throw; }
            } else {
                Inventory(folder,Join(folder,"files.sha256"));
                Directory.Move(folder,Root);
                try { Register(); }
                catch { Log("Unable to register in Settings. Installation is at "+Root);throw; }
            }
            Log("INSTALL OK "+Root);
            Message(warning??("Setup complete. Open "+Title+" Research Preview from Start."),false);
            if(warning!=null)Environment.ExitCode=2;
        } finally {RemoveScratch(tmp);}
    }
    static void RemoveIndex(string baseDir,string index){
        if(!File.Exists(index))throw new Exception("Missing installation inventory.");
        var folders=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var lines=File.ReadAllLines(index);
        foreach(string row in lines){
            string file=Path.GetFullPath(Join(baseDir,row.Substring(66)));
            if(!file.StartsWith(baseDir+"\\",StringComparison.OrdinalIgnoreCase))throw new IOException("Invalid file inventory");
            if(!File.Exists(file))continue;
            for(string dir=Path.GetDirectoryName(file);!Same(dir,baseDir);dir=Path.GetDirectoryName(dir)){
                RefuseLinks(dir);folders.Add(dir);
            }
            RefuseLinks(file);
            if(Hash(file)==row.Substring(0,64))File.Delete(file);
            else Log("Preserved modified file "+file);
        }
        File.Delete(index);
        foreach(string dir in folders.OrderByDescending(s=>s.Length)){
            if(Directory.Exists(dir)&&!Directory.EnumerateFileSystemEntries(dir).Any())Directory.Delete(dir);
        }
    }
    static void Uninstall(){
        if(!Same(Root,Registered()) || !File.Exists(Join(Root,"files.sha256")))throw new Exception("Cannot identify the registered preview.");
        RefuseLinks(Root);
        if(Same(Self,Join(Root,"Manage.exe"))){
            string copy=Join(Path.GetTempPath(),Slug+"-uninstall-"+Guid.NewGuid().ToString("N")+".exe");
            File.Copy(Self,copy);
            Process.Start(new ProcessStartInfo(copy,"--uninstall --confirmed --wait "+Process.GetCurrentProcess().Id+(Quiet?" --quiet":"")){WorkingDirectory=Path.GetTempPath(),UseShellExecute=false});
            return;
        }
        if(Option("--wait")!=null){
            try{using(var p=Process.GetProcessById(int.Parse(Option("--wait"))))p.WaitForExit(15000);}catch(ArgumentException){}
        }
        foreach(var p in Process.GetProcesses()){
            string file=null;
            try{file=p.MainModule.FileName;}catch{}finally{p.Dispose();}
            if(file!=null&&file.StartsWith(Root+"\\",StringComparison.OrdinalIgnoreCase))throw new Exception("Close the preview and its services before uninstalling.");
        }
        if(File.Exists(Join(Root,"cuda.sha256"))){
            RefuseLinks(Join(Root,"cuda"));RemoveIndex(Join(Root,"cuda"),Join(Root,"cuda.sha256"));
            if(!Directory.EnumerateFileSystemEntries(Join(Root,"cuda")).Any())Directory.Delete(Join(Root,"cuda"));
        }
        RemoveIndex(Root,Join(Root,"files.sha256"));
        if(!Directory.EnumerateFileSystemEntries(Root).Any())Directory.Delete(Root);
        using(var k=Registry.CurrentUser.OpenSubKey(Key)){
            if(File.Exists(Shortcut)&&Same(Hash(Shortcut),k.GetValue("ShortcutHash") as string))File.Delete(Shortcut);
        }
        Registry.CurrentUser.DeleteSubKey(Key);
        Log("UNINSTALL OK");
        Message("The application was removed. Research data and changed files were kept.",false);
    }
    static void Launch(bool gpu){
        Prerequisites();
        if(gpu){
            bool ok=false;
            try{ok=Driver()!=0&&Probe(Root,"cuda");}catch(Exception ex){Log(ex.Message);}
            if(!ok){
                gpu=false;
                Log("GPU unavailable. Starting CPU profile.");
                Message("CUDA could not complete the device check. Starting on CPU. Check the driver and runtime before retrying.",false);
            }
        }
        string role=gpu?"cuda":"cpu";
        if(!File.Exists(Join(Root,role+@"\python.exe")))throw new Exception("Required runtime is missing. Reinstall the preview.");
        var start=new ProcessStartInfo(Join(Root,Desktop)){WorkingDirectory=Root,UseShellExecute=false};
        start.EnvironmentVariables["REEFVISION_PREVIEW_RUNTIME"]=role;
        start.EnvironmentVariables["YOLO_AUTOINSTALL"]="false";
        using(var child=Process.Start(start))Log("LAUNCHED "+role+" "+child.Id);
    }
    static Label TextLine(string text,int left,int top,int width,int height,float size,bool bold){
        var l=new Label{Text=text,Left=left,Top=top,Width=width,Height=height,
            Font=new Font("Segoe UI",size,bold?FontStyle.Bold:FontStyle.Regular),ForeColor=Color.FromArgb(20,57,72)};
        window.Controls.Add(l);return l;
    }
    static Button ButtonAt(string text,int x,int y,int w,Action action){
        var b=new Button{Text=text,Left=x,Top=y,Width=w,Height=41,FlatStyle=FlatStyle.Flat,BackColor=Color.FromArgb(8,94,102),ForeColor=Color.White};
        b.Click+=delegate{action();};window.Controls.Add(b);return b;
    }
    static void Web(string address){Process.Start(new ProcessStartInfo(address){UseShellExecute=true});}
    static async void Execute(Action task){
        if(Busy)return;
        Busy=true;
        foreach(Control c in window.Controls)if(!(c is Label))c.Enabled=false;
        try{await Task.Run(task);Busy=false;window.Close();}
        catch(Exception ex){Busy=false;Fail(ex);foreach(Control c in window.Controls) c.Enabled=true;}
    }
    static void GUI(){
        bool added=Registered()!=null;
        bool hasGpu=added && File.Exists(Join(Root,@"cuda\python.exe"));
        int driver=Driver();
        window=new Form{Text=Title+"  |  Research Preview",ClientSize=new Size(610,490),Font=new Font("Segoe UI",10),BackColor=Color.White,FormBorderStyle=FormBorderStyle.FixedDialog,MaximizeBox=false,StartPosition=FormStartPosition.CenterScreen};
        window.FormClosing+=(o,e)=>{if(Busy)e.Cancel=true;};
        TextLine(Title,24,18,575,43,20,true);
        TextLine("Research Preview "+Version+"    /    Windows x64    /    Rafael Del Valle",26,63,565,26,10,false);
        TextLine("WebView2 "+(WebView()?"detected":"missing")+"    •    Visual C++ "+(VC()?"detected":"missing")+"    •    "+(driver>0?"NVIDIA driver detected":"No CUDA device"),26,104,570,28,10,true);
        TextLine(added?"Choose CPU for normal use. CUDA is checked before launch. If unavailable, the CPU runtime is used.":"Setup installs a private CPU runtime. It downloads verified CPython and wheel files directly from Python.org, PyPI and PyTorch. No global Python changes.",26,146,558,64,10,false);
        var path=new TextBox{Left=26,Top=214,Width=553,Text=Root,ReadOnly=added};
        window.Controls.Add(path);
        TextLine("CPU download @SIZE@. Optional CUDA adds up to @GPUSIZE@. Review vendor terms and prerequisites before continuing.",26,252,554,50,10,false);
        var gpu=new CheckBox{Text="Include CUDA acceleration (separate runtime)",Left=26,Top=306,Width=548,Height=28,Visible=!added,Enabled=driver!=0};
        window.Controls.Add(gpu);
        if(!added)ButtonAt("Download and install",26,346,205,()=>{string destination=path.Text.Trim();bool withCuda=gpu.Checked;Execute(()=>{Root=Path.GetFullPath(destination);Install(withCuda);});});
        else{
            ButtonAt("Start on CPU",26,346,168,()=>Execute(()=>Launch(false)));
            ButtonAt(hasGpu?"Start with CUDA":"Install CUDA",209,346,169,()=>Execute(()=>{if(hasGpu)Launch(true);else Install(true);})).Enabled=driver!=0||hasGpu;
        }
        ButtonAt("Prerequisites",393,346,186,delegate{
            var menu=new ContextMenuStrip();
            menu.Items.Add("Microsoft Visual C++ x64",null,(a,b)=>Web(VcUrl));
            menu.Items.Add("Microsoft WebView2",null,(a,b)=>Web(WebUrl));
            menu.Items.Add("NVIDIA drivers",null,(a,b)=>Web("https://www.nvidia.com/en-us/drivers/"));
            menu.Items.Add("Application and vendor notices",null,(a,b)=>ShowNotices());
            menu.Show(Cursor.Position);
        });
        status=TextLine(added?"Application files and research projects are stored separately.":"By continuing you request the selected third-party downloads. Separate vendor terms apply.",26,407,550,69,10,false);
        Application.Run(window);
    }
    static void ShowNotices(){
        using(var s=new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("terms.txt"))){
            var f=new Form{Text="Prerequisites and licenses",ClientSize=new Size(650,515),StartPosition=FormStartPosition.CenterParent};
            f.Controls.Add(new RichTextBox{ReadOnly=true,Text=s.ReadToEnd(),Dock=DockStyle.Fill,Font=new Font("Segoe UI",10),WordWrap=true});f.ShowDialog(window);
        }
    }
    static void Fail(Exception ex){
        Environment.ExitCode=1;
        if(LogFile!=null)Log("ERROR "+ex.Message);
        Message(ex.Message+Environment.NewLine+"Setup log: "+LogFile,true);
    }
    [STAThread] static void Main(){
        Application.EnableVisualStyles();
        SetDefaultDllDirectories(0x800);
        Quiet=Args.Contains("--quiet");
        try {
            LogFile=Path.GetFullPath(Option("--log")??Join(Path.GetTempPath(),Slug+"-preview-"+Guid.NewGuid().ToString("N")+".log"));
            Root=Path.GetFullPath(Option("--folder")??Registered()??Join(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),@"Programs\"+Slug+"-RP1"));
            Media=Option("--media");
            if(Media!=null)Media=Path.GetFullPath(Media);
            Log("WebView2="+WebView()+" VC="+VC()+" CUDA driver API="+Driver());
            if(Args.Contains("--uninstall")){
                if(Quiet||Args.Contains("--confirmed")||MessageBox.Show("Remove "+Title+" Research Preview? Research projects will be kept.",Title,MessageBoxButtons.YesNo)==DialogResult.Yes)Uninstall();
            }else if(Quiet){
                if(Args.Contains("--launch"))Launch(Args.Contains("--cuda"));
                else if(Args.Contains("--check")){Prerequisites();if(!Probe(Root,Args.Contains("--cuda")?"cuda":"cpu"))throw new Exception("Runtime check failed");}
                else if(Args.Contains("--install")&&Args.Contains("--accept"))Install(Args.Contains("--cuda"));
                else throw new Exception("An explicit action and --accept for installation are required.");
            }else GUI();
        }catch(Exception e){Fail(e);}
    }
}
