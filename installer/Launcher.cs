using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Collections.Generic;
using System.Windows.Forms;

internal static class Program {
    internal const string MutexName = @"Local\TRACE.Desktop.v1";
    internal const string EventName = @"Local\TRACE.Desktop.Open.v1";
    [STAThread]
    static int Main(string[] args) {
        if (Array.IndexOf(args, "--self-test") >= 0) {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            return File.Exists(Path.Combine(root, "runtime", "python.exe")) &&
                   File.Exists(Path.Combine(root, "trace_desktop.py")) ? 0 : 2;
        }
        bool first;
        using (var mutex = new Mutex(true, MutexName, out first)) {
            if (!first) {
                try { using (var signal = EventWaitHandle.OpenExisting(EventName)) signal.Set(); }
                catch (WaitHandleCannotBeOpenedException) { }
                return 0;
            }
            try {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new TraceContext());
            } catch (Exception ex) {
                MessageBox.Show("Не удалось открыть TRACE.\n\n" + ex.Message,
                                "TRACE", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            } finally { mutex.ReleaseMutex(); }
        }
        return 0;
    }
}

internal sealed class TraceContext : ApplicationContext {
    readonly string root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
    readonly string data = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "TRACE");
    readonly NotifyIcon tray;
    readonly System.Windows.Forms.Timer timer;
    readonly EventWaitHandle openSignal = new EventWaitHandle(false, EventResetMode.AutoReset, Program.EventName);
    readonly object logLock = new object();
    readonly Control dispatcher = new Control();
    readonly DateTime started = DateTime.UtcNow;
    Process worker;
    StreamWriter log;
    string address;
    bool ready, closing, polling;
    string startupFailure;

    internal TraceContext() {
        IntPtr dispatchHandle = dispatcher.Handle;
        Directory.CreateDirectory(data);
        log = new StreamWriter(Path.Combine(data, "launcher.log"), true, new UTF8Encoding(false));
        log.AutoFlush = true;
        log.WriteLine("\n--- TRACE " + DateTime.Now.ToString("s") + " ---");
        var menu = new ContextMenuStrip();
        menu.Items.Add("Открыть TRACE", null, delegate { Open(); });
        menu.Items.Add("Папка отчётов и журналов", null, delegate { Process.Start("explorer.exe", data); });
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Завершить TRACE", null, delegate { Stop(); });
        tray = new NotifyIcon {
            Icon = new Icon(Path.Combine(root, "TRACE.ico")),
            Text = "TRACE — подготовка…", Visible = true, ContextMenuStrip = menu
        };
        tray.DoubleClick += delegate { Open(); };
        timer = new System.Windows.Forms.Timer { Interval = 750 };
        timer.Tick += Tick;
        try { StartWorker(); timer.Start(); }
        catch { tray.Dispose(); log.Dispose(); openSignal.Dispose(); throw; }
    }

    void WriteLog(string line) {
        if (line != null) lock (logLock) { if (log != null) log.WriteLine(line); }
    }

    void StartWorker() {
        int port = 0;
        for (int candidate = 8787; candidate < 8837; candidate++) {
            var probe = new TcpListener(IPAddress.Loopback, candidate);
            try { probe.Start(); port = candidate; break; }
            catch (SocketException) { }
            finally { probe.Stop(); }
        }
        if (port == 0) throw new IOException("Не найден свободный локальный порт.");
        address = "http://127.0.0.1:" + port;
        worker = new Process();
        worker.StartInfo = new ProcessStartInfo {
            FileName = Path.Combine(root, "runtime", "python.exe"),
            Arguments = "-B -u \"" + Path.Combine(root, "trace_desktop.py") + "\" --port " + port,
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        worker.StartInfo.EnvironmentVariables["TRACE_DATA_DIR"] = data;
        worker.StartInfo.EnvironmentVariables["TRACE_DEVICE"] = "cpu";
        worker.StartInfo.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        worker.OutputDataReceived += delegate(object s, DataReceivedEventArgs e) { WriteLog(e.Data); };
        worker.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e) { WriteLog(e.Data); };
        worker.Start(); worker.BeginOutputReadLine(); worker.BeginErrorReadLine();
    }

    Dictionary<string, object> Health() {
        var request = (HttpWebRequest)WebRequest.Create(address + "/api/health");
        request.Proxy = null; request.Timeout = 10000; request.ReadWriteTimeout = 10000;
        using (var response = request.GetResponse())
        using (var reader = new StreamReader(response.GetResponseStream()))
            return new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(reader.ReadToEnd());
    }

    void Tick(object sender, EventArgs e) {
        if (closing) return;
        if (openSignal.WaitOne(0)) Open();
        if (startupFailure != null || worker.HasExited) {
            timer.Stop();
            MessageBox.Show(startupFailure ?? "TRACE завершился. Подробности: " + Path.Combine(data, "launcher.log"),
                            "TRACE", MessageBoxButtons.OK, MessageBoxIcon.Error);
            Shutdown(); return;
        }
        if (ready || polling) return;
        if ((DateTime.UtcNow - started).TotalMinutes > 3) {
            startupFailure = "Запуск занял слишком много времени. Журнал: " + Path.Combine(data, "launcher.log");
            return;
        }
        polling = true;
        ThreadPool.QueueUserWorkItem(delegate {
            try {
                var health = Health();
                object healthRoot, status;
                if (health.TryGetValue("project_root", out healthRoot) &&
                    String.Equals(Convert.ToString(healthRoot).TrimEnd('\\'), root, StringComparison.OrdinalIgnoreCase) &&
                    health.TryGetValue("status", out status) && Convert.ToString(status) == "ready") {
                    dispatcher.BeginInvoke((MethodInvoker)delegate {
                        if (!closing && !ready) { ready = true; tray.Text = "TRACE — работает локально"; Open(); }
                    });
                }
            } catch (WebException) { }
              catch (Exception ex) { WriteLog(ex.ToString()); }
            finally { polling = false; }
        });
    }

    void Open() {
        if (!ready || closing) return;
        try { Process.Start(new ProcessStartInfo(address + "/") { UseShellExecute = true }); }
        catch (Exception ex) { MessageBox.Show("Откройте в браузере " + address + "\n" + ex.Message, "TRACE"); }
    }

    void Stop() {
        if (closing) return;
        // Closing the tray can interrupt inference; give the user a deliberate choice.
        if (MessageBox.Show("Завершить TRACE? Если идёт анализ, он будет остановлен.", "TRACE",
                            MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes) Shutdown();
    }

    void Shutdown() {
        if (closing) return;
        closing = true; timer.Stop(); tray.Visible = false;
        if (worker != null && !worker.HasExited) {
            try { worker.StandardInput.WriteLine("stop"); worker.StandardInput.Flush(); }
            catch (IOException) { }
            if (!worker.WaitForExit(5000)) { worker.Kill(); worker.WaitForExit(3000); }
        }
        worker.Dispose(); timer.Dispose(); tray.Dispose(); dispatcher.Dispose(); openSignal.Dispose();
        lock (logLock) { log.Dispose(); log = null; }
        ExitThread();
    }

    protected override void ExitThreadCore() {
        if (!closing) { Shutdown(); return; }
        base.ExitThreadCore();
    }
}
