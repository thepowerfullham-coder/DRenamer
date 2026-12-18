using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using DrawingRenamer;

// Standalone opt-in diagnostic. The desktop and the existing Drive benchmark are unchanged.
internal static class BackendPairLab
{
    private const string WorkerArg = "--backend-pair-worker";
    private const string TestWorkerArg = "--backend-pair-test-worker";
    private const string Ready = "backend-pair-worker/1";
    private static readonly TimeSpan ChildTimeout = TimeSpan.FromMinutes(5);
    private static readonly TimeSpan CancelGrace = TimeSpan.FromSeconds(5);
    private const long MaxPdfBytes = 256 * 1024 * 1024L;
    private const long MaxSetBytes = 768 * 1024 * 1024L;

    private sealed record Work(string[] Files, string? Adapter, bool Adaptive, int WarmPasses, byte[] Nonce);
    private sealed record Observation(string Fields, string Source, RecognitionStatus Status, double Ms,
        long SessionInitMs, long OnnxRunMs, int OnnxCalls, string OnnxWidthHistogram, int Width320Calls,
        OcrPerformanceProfile.WorkMeasurement Focused, OcrPerformanceProfile.WorkMeasurement TokenEvidence, double?[] Scores);
    private sealed record Pass(double AnalyzeSumMs, Observation[] Docs);
    private sealed record Trial(string Backend, int? DxgiIndex, Pass[] Passes, long ProcessPeakWorkingSetBytes,
        ulong? AdapterDedicatedCapacityBytes, ulong? ProcessLocalUsageMaxSampleBytes,
        ulong? ProcessNonLocalUsageMaxSampleBytes, int DxgiMemorySamples);
    private sealed record Sample(int Round, double SpawnToReadyMs, Trial Result);
    private sealed record Input(string Path, long Bytes, DateTime WriteUtc);
    private sealed class InvalidMeasurement(int code) : Exception { public int Code { get; } = code; }

    internal static bool IsCommand(string arg) => arg is "--backend-pair" or "--backend-pair-self-test" or WorkerArg or TestWorkerArg;

    internal static int Run(string[] args)
    {
        if (args[0] is WorkerArg or TestWorkerArg)
        {
            // Internal local process protocol only; no file/field signatures on an interactive terminal.
            if (args.Length != 1 || !Console.IsInputRedirected || !Console.IsOutputRedirected) return 2;
            using var interrupted = new CancellationTokenSource();
            try
            {
                Console.WriteLine(Ready);
                var line = Console.ReadLine();
                if (line is null) return 3;
                if (args[0] == TestWorkerArg)
                {
                    if (line != "self-test") return 2;
                    return Console.ReadLine() == "cancel" ? 3 : 2;
                }
                var work = JsonSerializer.Deserialize<Work>(line) ?? throw new InvalidDataException();
                var control = new Thread(() =>
                {
                    try { if (Console.ReadLine() is null or "cancel") interrupted.Cancel(); }
                    catch (Exception e) when (e is IOException or ObjectDisposedException) { }
                }) { IsBackground = true };
                control.Start();
                var trial = Measure(work, interrupted.Token);
                interrupted.Token.ThrowIfCancellationRequested();
                Console.WriteLine(JsonSerializer.Serialize(trial));
                return 0;
            }
            catch (OperationCanceledException) { return 3; }
            catch (InvalidMeasurement e) { return e.Code; }
            catch (Exception e) when (e is not OutOfMemoryException) { return 1; }
        }

        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler handler = (_, e) => { e.Cancel = true; cancel.Cancel(); };
        Console.CancelKeyPress += handler;
        try
        {
            if (args is ["--backend-pair-self-test"]) return SelfTest(cancel.Token).GetAwaiter().GetResult();
            if (args.Length is not (4 or 5 or 6) || args[0] != "--backend-pair" ||
                args[3] is not ("legacy" or "adaptive"))
            {
                Console.Error.WriteLine("Usage: --backend-pair LOCAL_PDF_FOLDER EXACT_DXGI_NAME legacy|adaptive [WARM_PASSES=2] [COLD_PAIRS=2 or 4]");
                return Fail("bad-argument", 2);
            }
            var warm = args.Length >= 5 ? int.Parse(args[4], NumberStyles.None, CultureInfo.InvariantCulture) : 2;
            var pairs = args.Length == 6 ? int.Parse(args[5], NumberStyles.None, CultureInfo.InvariantCulture) : 2;
            if (warm is < 1 or > 5 || pairs is not (2 or 4)) return Fail("bad-pass-or-pair-count", 2);
            return Pair(args[1], args[2], args[3] == "adaptive", warm, pairs, cancel.Token).GetAwaiter().GetResult();
        }
        catch (OperationCanceledException) { return Fail("cancelled", 3); }
        catch (TimeoutException) { return Fail("worker-timeout", 6); }
        catch (FormatException) { return Fail("bad-argument", 2); }
        catch (OverflowException) { return Fail("bad-argument", 2); }
        catch (InvalidMeasurement e) { return Fail("not-a-valid-backend-measurement", e.Code); }
        catch (Exception e) when (e is not OutOfMemoryException) { return Fail(e.GetType().Name, 1); }
        finally { Console.CancelKeyPress -= handler; }
    }

    private static async Task<int> Pair(string folder, string name, bool adaptive, int warm, int pairs, CancellationToken token)
    {
        var adapter = Select(name);
        var root = Path.GetFullPath(folder);
        var dir = new DirectoryInfo(root);
        if (!dir.Exists || root.StartsWith(@"\\", StringComparison.Ordinal) ||
            new DriveInfo(Path.GetPathRoot(root)!).DriveType == DriveType.Network || Reparse(dir))
            return Fail("only-a-local-flat-pdf-folder-is-allowed", 2);
        // No OCR pre-screening: that would silently warm the CPU or drop hard scans.
        var files = dir.EnumerateFiles("*.pdf", SearchOption.TopDirectoryOnly).Where(f => f.Extension.Equals(".pdf", StringComparison.OrdinalIgnoreCase))
            .Take(6).OrderBy(f => f.Name, StringComparer.OrdinalIgnoreCase).ThenBy(f => f.Name, StringComparer.Ordinal).ToArray();
        if (files.Length is < 1 or > 5 || files.Any(f => (f.Attributes & FileAttributes.ReparsePoint) != 0 ||
            f.Length is <= 0 or > MaxPdfBytes) || files.Sum(f => f.Length) > MaxSetBytes)
            return Fail("use-one-to-five-regular-local-pdfs-within-size-bounds", 2);
        var input = files.Select(f => new Input(f.FullName, f.Length, f.LastWriteTimeUtc)).ToArray();
        var paths = input.Select(f => f.Path).ToArray();
        var tokenKey = RandomNumberGenerator.GetBytes(32);
        var samples = new List<Sample>();
        for (var round = 0; round < pairs; round++)
        {
            foreach (var nameOrCpu in Order(round, adapter.Name))
            {
                token.ThrowIfCancellationRequested();
                if (input.Any(x => !Unchanged(x))) return Fail("input-changed", 4);
                var sample = await CallWorker(WorkerArg, JsonSerializer.Serialize(new Work(paths, nameOrCpu, adaptive, warm, tokenKey)), token)
                    .ConfigureAwait(false);
                if (sample.ExitCode != 0) return Fail("inference-worker-failed-or-provider-fallback", sample.ExitCode);
                var data = JsonSerializer.Deserialize<Trial>(sample.Output) ?? throw new InvalidDataException();
                if (data.Backend != (nameOrCpu is null ? "CPU" : "DirectML") ||
                    data.DxgiIndex != (nameOrCpu is null ? null : adapter.DxgiIndex) || data.Passes.Length != warm + 1 ||
                    data.Passes.Any(p => p.Docs.Length != paths.Length)) return Fail("worker-protocol-mismatch", 4);
                samples.Add(new(round, sample.SpawnToReadyMs, data));
            }
        }
        if (input.Any(x => !Unchanged(x))) return Fail("input-changed", 4);
        var reference = samples[0].Result.Passes[0].Docs;
        var cpuOcr = reference.Count(d => d.OnnxCalls > 0);
        if (cpuOcr == 0) return Fail("no-onnx-recognition-on-the-selected-pdfs", 4);
        var mismatch = 0;
        var statusMismatch = 0;
        var workloadDifferences = 0;
        var shapeDifferences = 0;
        var scorePresenceDifferences = 0;
        var confidenceDelta = 0d;
        foreach (var sample in samples)
        foreach (var pass in sample.Result.Passes)
        for (var i = 0; i < reference.Length; i++)
        {
            var a = reference[i]; var b = pass.Docs[i];
            if (a.Source != b.Source) return Fail("input-content-changed", 4);
            if (a.Fields != b.Fields) mismatch++;
            if (a.Status != b.Status) statusMismatch++;
            if (a.OnnxCalls != b.OnnxCalls) workloadDifferences++;
            if (a.OnnxWidthHistogram != b.OnnxWidthHistogram) shapeDifferences++;
            if (a.Scores.Select(x => x.HasValue).SequenceEqual(b.Scores.Select(x => x.HasValue)) is false) scorePresenceDifferences++;
            foreach (var scores in a.Scores.Zip(b.Scores))
                if (scores is (double left, double right)) confidenceDelta = Math.Max(confidenceDelta, Math.Abs(left-right));
        }
        var cores = samples.GroupBy(s => s.Result.Backend).ToDictionary(g => g.Key, Summarize);
        var valid = mismatch == 0 && workloadDifferences == 0 && shapeDifferences == 0 && scorePresenceDifferences == 0;
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            schema = 1, skill = "paired-pdf-backend", mode = adaptive ? "adaptive" : "legacy", adapter = adapter.Name,
            dxgiIndex = adapter.DxgiIndex, language = "rus", readSheetNumber = true, detectPageAlignment = true,
            cases = reference.Length, casesWithCpuOnnx = cpuOcr, warmPassesPerWorker = warm, pairs,
            executionOrder = samples.Select(s => s.Result.Backend),
            exactFieldsAndRecognitionStatus = mismatch == 0, signatureDifferences = mismatch, statusMismatch,
            onnxCallCountDifferences = workloadDifferences, onnxWidthHistogramDifferences = shapeDifferences,
            scorePresenceDifferences, maxMatchedOcrConfidenceDelta = mismatch == 0 && scorePresenceDifferences == 0 ? confidenceDelta : (double?)null,
            eligibleForTimingComparison = valid, documentNodePlacement = "not-traced",
            coreSha256 = HashFile(typeof(DrawingAnalyzer).Assembly.Location),
            eslavModelSha256 = HashFile(Path.Combine(AppContext.BaseDirectory, "ppocr", "eslav_PP-OCRv5_rec_mobile.onnx")),
            // These are binary identities, not a second parent-side ORT initialization.
            onnxRuntimeSha256 = HashLocalBinary("onnxruntime.dll"),
            directMlBinarySha256 = HashLocalBinary("DirectML.dll"), backends = cores
        }));
        return valid ? 0 : 5;
    }

    private static object Summarize(IEnumerable<Sample> samples)
    {
        var rows = samples.ToArray();
        var cold = rows.Select(r => r.Result.Passes[0]).ToArray();
        var warm = rows.SelectMany(r => r.Result.Passes.Skip(1)).ToArray();
        var coldDocs = cold.SelectMany(p => p.Docs).ToArray();
        var warmDocs = warm.SelectMany(p => p.Docs).ToArray();
        return new
        {
            freshProcesses = rows.Length, spawnToWorkerProtocolMs = Percentiles(rows.Select(s => s.SpawnToReadyMs)),
            freshProcessFirstDocMs = Percentiles(cold.Select(p => p.Docs[0].Ms)),
            freshPassAnalyzeSumMs = Percentiles(cold.Select(p => p.AnalyzeSumMs)),
            freshPassSessionInitMs = Percentiles(cold.Select(p => (double)p.Docs.Sum(d => d.SessionInitMs))),
            warmPassAnalyzeSumMs = Percentiles(warm.Select(p => p.AnalyzeSumMs)), warmDocMs = Percentiles(warmDocs.Select(d => d.Ms)),
            freshOnnxRunMs = coldDocs.Sum(d => d.OnnxRunMs), freshOnnxCalls = coldDocs.Sum(d => d.OnnxCalls),
            warmOnnxRunMs = warmDocs.Sum(d => d.OnnxRunMs), warmOnnxCalls = warmDocs.Sum(d => d.OnnxCalls),
            freshWidth320Calls = coldDocs.Sum(d => d.Width320Calls), warmWidth320Calls = warmDocs.Sum(d => d.Width320Calls),
            freshFocusedRecovery = WorkTotals(coldDocs.Select(d => d.Focused)),
            warmFocusedRecovery = WorkTotals(warmDocs.Select(d => d.Focused)),
            freshTokenEvidence = WorkTotals(coldDocs.Select(d => d.TokenEvidence)),
            warmTokenEvidence = WorkTotals(warmDocs.Select(d => d.TokenEvidence)),
            processPeakWorkingSetBytes = rows.Max(s => s.Result.ProcessPeakWorkingSetBytes),
            adapterDedicatedCapacityBytes = rows.Max(s => s.Result.AdapterDedicatedCapacityBytes),
            processLocalUsageMaxSampleBytes = rows.Max(s => s.Result.ProcessLocalUsageMaxSampleBytes),
            processNonLocalUsageMaxSampleBytes = rows.Max(s => s.Result.ProcessNonLocalUsageMaxSampleBytes),
            dxgiMemorySamples = rows.Sum(s => s.Result.DxgiMemorySamples),
        };
    }

    private static object WorkTotals(IEnumerable<OcrPerformanceProfile.WorkMeasurement> records)
    {
        var a = records.ToArray();
        return new { scopes = a.Sum(x => x.Calls), nestedOnnxAttempts = a.Sum(x => x.OnnxCalls), elapsedMs = a.Sum(x => x.ElapsedMilliseconds) };
    }

    private static Trial Measure(Work work, CancellationToken token)
    {
        if (work.Files.Length is < 1 or > 5 || work.Nonce.Length != 32 || work.WarmPasses is < 1 or > 5)
            throw new InvalidDataException();
        var localFiles = work.Files.Select(path => new FileInfo(path)).ToArray();
        if (localFiles.Any(f => !f.Exists || !f.Extension.Equals(".pdf", StringComparison.OrdinalIgnoreCase) ||
            f.FullName.StartsWith(@"\\", StringComparison.Ordinal) || new DriveInfo(Path.GetPathRoot(f.FullName)!).DriveType == DriveType.Network ||
            f.Directory is null || Reparse(f.Directory) || (f.Attributes & FileAttributes.ReparsePoint) != 0 ||
            f.Length is <= 0 or > MaxPdfBytes) || localFiles.Sum(f => f.Length) > MaxSetBytes) throw new InvalidMeasurement(2);
        var dml = work.Adapter is null ? null : Select(work.Adapter);
        var options = new RecognitionOptions(Languages: "rus") { ReadSheetNumber = true, DetectPageAlignment = true,
            AdaptiveOcr = work.Adaptive, UseGpu = dml is not null, GpuAdapterName = dml?.Name };
        var analyzer = new DrawingAnalyzer();
        using var memory = dml is not null ? BenchmarkVideoMemory.TryOpen(dml) : null;
        memory?.Sample();
        var passes = new Pass[work.WarmPasses + 1];
        for (var pass = 0; pass < passes.Length; pass++)
        {
            var docs = new Observation[work.Files.Length];
            for (var i = 0; i < docs.Length; i++)
            {
                token.ThrowIfCancellationRequested();
                var profile = new OcrPerformanceProfile();
                RecognitionResult r;
                long start = Stopwatch.GetTimestamp();
                using (profile.Activate()) r = analyzer.Analyze(work.Files[i], options, token);
                double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                token.ThrowIfCancellationRequested();
                if (r.OcrGpuFellBackToCpu || r.Status == RecognitionStatus.Error || r.SourceHash is null) throw new InvalidMeasurement(4);
                memory?.Sample();
                docs[i] = new(Signature(work.Nonce, r), Attest(work.Nonce, r.SourceHash), r.Status, elapsed,
                    profile.Milliseconds("SessionInit"), profile.Milliseconds("OnnxRun"), profile.OnnxCalls,
                    Attest(work.Nonce, profile.OnnxInputWidthCounts.Select(x => new { x.Width, x.Count })), profile.Width320Calls,
                    profile.WorkSummary("FocusedRecovery"), profile.WorkSummary("TokenEvidence"),
                    r.Candidates.Select(c => c.OcrConfidence is double x && double.IsFinite(x) ? x : (double?)null).ToArray());
            }
            // Sum timed Analyze calls: excludes serial hashing/comparison and memory polls.
            passes[pass] = new(docs.Sum(d => d.Ms), docs);
        }
        using var process = Process.GetCurrentProcess();
        return new(dml is null ? "CPU" : "DirectML", dml?.DxgiIndex, passes, process.PeakWorkingSet64,
            memory?.DedicatedCapacityBytes, memory?.LocalUsageMaxSampleBytes, memory?.NonLocalUsageMaxSampleBytes,
            memory?.SuccessfulSamples ?? 0);
    }

    private static string Signature(byte[] nonce, RecognitionResult r) => Attest(nonce, new
    {
        r.Status, r.PageCount, PageTurns = r.PageTurns?.OrderBy(p => p.Key), PageAlignments = r.PageAlignments?.OrderBy(p => p.Key),
        Candidates = r.Candidates.Select(c => new
        {
            c.Designation, c.Name, c.NameWithoutDocumentType, c.Page, c.Turn, c.SheetNumber, c.Regions,
            c.Verified, c.PreviewOnlyGeometry, c.AdaptiveConflict, c.Method
        })
    });

    private static string Attest<T>(byte[] key, T value) => Convert.ToHexString(HMACSHA256.HashData(key, JsonSerializer.SerializeToUtf8Bytes(value)));
    private static string? HashLocalBinary(string file)
    {
        var path = Path.Combine(AppContext.BaseDirectory, file);
        return File.Exists(path) ? HashFile(path) : null;
    }
    private static string HashFile(string path) { using var f = File.OpenRead(path); return Convert.ToHexString(SHA256.HashData(f)); }

    private static bool Reparse(DirectoryInfo dir)
    {
        for (DirectoryInfo? p = dir; p is not null; p = p.Parent)
            if ((p.Attributes & FileAttributes.ReparsePoint) != 0) return true;
        return false;
    }

    private static bool Unchanged(Input state)
    {
        var file = new FileInfo(state.Path);
        return file.Exists && (file.Attributes & FileAttributes.ReparsePoint) == 0 &&
            state.Bytes == file.Length && state.WriteUtc == file.LastWriteTimeUtc;
    }

    private static OcrGpuAdapter Select(string name)
    {
        var hit = OcrGpuAdapters.Enumerate().Where(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase)).Take(2).ToArray();
        return hit.Length == 1 ? hit[0] : throw new InvalidMeasurement(2);
    }

    private static string?[] Order(int round, string adapter) => round % 2 == 0 ? [null, adapter] : [adapter, null];
    private static object Percentiles(IEnumerable<double> observations)
    {
        var a = observations.Order().ToArray();
        return new { n = a.Length, p50 = Rank(a, .50), p95 = Rank(a, .95) };
    }
    private static double Rank(double[] sorted, double p) => sorted[(int)Math.Ceiling(p * sorted.Length) - 1];

    private static Process StartWorker(string arg)
    {
        var binary = Environment.ProcessPath ?? throw new InvalidOperationException();
        var setup = new ProcessStartInfo(binary) { UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(binary).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
            setup.ArgumentList.Add(Assembly.GetEntryAssembly()!.Location);
        setup.ArgumentList.Add(arg);
        return Process.Start(setup) ?? throw new InvalidOperationException();
    }

    private static async Task<(int ExitCode, string Output, double SpawnToReadyMs)> CallWorker(string arg, string payload, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(token);
        deadline.CancelAfter(ChildTimeout);
        var timer = Stopwatch.StartNew();
        using var p = StartWorker(arg);
        var errors = p.StandardError.BaseStream.CopyToAsync(Stream.Null);
        try
        {
            if (await p.StandardOutput.ReadLineAsync(deadline.Token).ConfigureAwait(false) != Ready) throw new InvalidDataException();
            var startup = timer.Elapsed.TotalMilliseconds;
            await p.StandardInput.WriteLineAsync(payload.AsMemory(), deadline.Token).ConfigureAwait(false);
            await p.StandardInput.FlushAsync(deadline.Token).ConfigureAwait(false);
            var contents = p.StandardOutput.ReadToEndAsync(deadline.Token);
            await p.WaitForExitAsync(deadline.Token).ConfigureAwait(false);
            await errors.ConfigureAwait(false);
            return (p.ExitCode, await contents.ConfigureAwait(false), startup);
        }
        catch
        {
            await RequestStop(p).ConfigureAwait(false);
            if (deadline.IsCancellationRequested && !token.IsCancellationRequested) throw new TimeoutException();
            throw;
        }
    }

    private static async Task<bool> RequestStop(Process p)
    {
        if (p.HasExited) return true;
        try
        {
            using var grace = new CancellationTokenSource(CancelGrace);
            await p.StandardInput.WriteLineAsync("cancel".AsMemory(), grace.Token).ConfigureAwait(false);
            await p.StandardInput.FlushAsync(grace.Token).ConfigureAwait(false);
            await p.WaitForExitAsync(grace.Token).ConfigureAwait(false);
            return true;
        }
        catch (Exception e) when (e is IOException or InvalidOperationException or OperationCanceledException)
        {
            // Only our diagnostic child, never the desktop or unrelated processes.
            try { if (!p.HasExited) p.Kill(entireProcessTree: true); }
            catch (InvalidOperationException) when (p.HasExited) { }
            using var reap = new CancellationTokenSource(TimeSpan.FromSeconds(2));
            try { await p.WaitForExitAsync(reap.Token).ConfigureAwait(false); }
            catch (OperationCanceledException) { }
            return false;
        }
    }

    private static async Task<int> SelfTest(CancellationToken token)
    {
        var nonce = RandomNumberGenerator.GetBytes(32);
        var a = new Candidate("АБВГ.123456.001", "Кронштейн", 1, 0, new(Area.Full, Area.Full), "test");
        var r = new RecognitionResult(RecognitionStatus.Ready, 1, [a], "test");
        var sig = Signature(nonce, r);
        if (sig != Signature(nonce, r with { Candidates = [a with { OcrConfidence = .45 }] }) ||
            sig == Signature(nonce, r with { Status = RecognitionStatus.Review }) ||
            sig == Signature(nonce, r with { Candidates = [a with { Designation = "АБВГ.123456.002" }] }) ||
            sig == Signature(nonce, r with { Candidates = [a with { Name = "Планка" }] }) ||
            sig == Signature(nonce, r with { Candidates = [a with { SheetNumber = 2 }] }) ||
            Signature(nonce, r with { Candidates = [a, a with { Page = 2 }] }) ==
                Signature(nonce, r with { Candidates = [a with { Page = 2 }, a] }) ||
            !Order(0, "test").SequenceEqual(new string?[] { null, "test" }) ||
            !Order(1, "test").SequenceEqual(new string?[] { "test", null }) || Rank([10, 20], .95) != 20)
            throw new InvalidDataException();
        using var p = StartWorker(TestWorkerArg);
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(token);
        deadline.CancelAfter(TimeSpan.FromSeconds(20));
        try
        {
            if (await p.StandardOutput.ReadLineAsync(deadline.Token).ConfigureAwait(false) != Ready) throw new InvalidDataException();
            await p.StandardInput.WriteLineAsync("self-test".AsMemory(), deadline.Token).ConfigureAwait(false);
            await p.StandardInput.FlushAsync(deadline.Token).ConfigureAwait(false);
            if (!await RequestStop(p).ConfigureAwait(false) || p.ExitCode != 3) throw new InvalidDataException();
        }
        finally { if (!p.HasExited) await RequestStop(p).ConfigureAwait(false); }
        Console.WriteLine("{\"backendPairSelfTest\":true,\"scope\":\"status,field,order,process-cancellation-protocol; no OCR or GPU\"}");
        return 0;
    }

    private static int Fail(string code, int exit)
    {
        Console.WriteLine(JsonSerializer.Serialize(new { schema = 1, skill = "paired-pdf-backend", error = code, exit }));
        return exit;
    }
}
