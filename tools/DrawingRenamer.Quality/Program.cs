using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using DrawingRenamer;
using Quality;

var json = new JsonSerializerOptions {
    WriteIndented = true, PropertyNameCaseInsensitive = true,
    UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
};
using var cancel = new CancellationTokenSource();
Console.CancelKeyPress += (_,e) => { e.Cancel = true; cancel.Cancel(); };
RunProgress? progress = null;
try
{
    if (args is ["--stress", var synthetic, var stressMode]) return Stress.Run(synthetic,stressMode,cancel.Token);
    if (args is ["--self-test"]) { SelfTest.Run(); Console.WriteLine("{\"selfTest\":true}"); return 0; }
    if (args is ["--compare", var left, var right])
    {
        Pair Read(string file) => JsonSerializer.Deserialize<Pair>(File.ReadAllText(file),json)
            ?? throw new InvalidDataException();
        var a = Read(left); var b = Read(right);
        if (a.Schema != 2 || b.Schema != 2 || !Measures.ComparableModes(a.Mode,b.Mode) ||
            a.Backend != b.Backend || a.Fingerprint != b.Fingerprint || a.Cases.Length == 0 ||
            a.Cases.Length != b.Cases.Length ||
            (b.Mode == "adaptive-symbols" && b.Cases.Any(c=>c.TokenReview is null)) ||
            a.Cases.Where((x,i)=>x.Index!=i || b.Cases[i].Index!=i ||
                x.Group!=b.Cases[i].Group || x.Category!=b.Cases[i].Category ||
                x.WarmMs.Length!=b.Cases[i].WarmMs.Length).Any())
            throw new InvalidDataException("pair mismatch");
        var pairs = a.Cases.Zip(b.Cases).ToArray();
        object Compare((Observation First, Observation Second)[] slice) => new {
            cases=slice.Length, baseline=Measures.Summary(slice.Select(p=>p.First)), adaptive=Measures.Summary(slice.Select(p=>p.Second)),
            newWrongReady=slice.Count(p=>!Measures.WrongReady(p.First)&&Measures.WrongReady(p.Second)),
            newWrongHighScore=slice.Count(p=>!(p.First.RawOcrScore >= .90 && Measures.Wrong(p.First)) && p.Second.RawOcrScore >= .90 && Measures.Wrong(p.Second)),
            newUnsafeReadyOnLabeledReview=slice.Count(p=>p.First.ExpectedStatus=="Review"&&p.First.Status!="Ready"&&p.Second.Status=="Ready"),
            fixedDesignations=slice.Count(p=>p.First.D is {Exact:false} && p.Second.D is {Exact:true}),
            regressedDesignations=slice.Count(p=>p.First.D is {Exact:true} && p.Second.D is {Exact:false}),
            fixedNames=slice.Count(p=>p.First.N is {Exact:false} && p.Second.N is {Exact:true}),
            regressedNames=slice.Count(p=>p.First.N is {Exact:true} && p.Second.N is {Exact:false}),
            changedStatus=slice.Count(p=>p.First.Status!=p.Second.Status),
        };
        var comparison=pairs.GroupBy(p=>p.First.Group).ToDictionary(g=>g.Key,g=>Compare(g.ToArray()));
        Console.WriteLine(JsonSerializer.Serialize(new { schema=1, matchedInputs=true, leftMode=a.Mode, rightMode=b.Mode, byGroup=comparison },json));
        return 0; // measurement; not release approval
    }
    if (args.Length >= 6 && args[^1] == "--progress")
    {
        progress = new RunProgress(Console.Error);
        args = args[..^1];
    }
    if (args.Length is not (5 or 6) || args[2] is not ("baseline" or "adaptive" or "adaptive-symbols") ||
        !int.TryParse(args[4],out int passes) || passes is <1 or >10)
    {
        Console.Error.WriteLine("usage: MANIFEST LOCAL_PDF_ROOT baseline|adaptive|adaptive-symbols cpu|EXACT_DXGI_NAME WARM_PASSES [NEW_LOCAL_PAIR_JSON] [--progress] ; or --compare LEFT RIGHT; or --self-test"); return 2;
    }
    string mode=args[2], backend=args[3], root=Path.GetFullPath(args[1]);
    // Keep source-compatible with the old Core. Reject unsupported modes rather than silently
    // running phase 1 twice, before accessing corpus files or touching a pair-output path.
    var options=new RecognitionOptions(Languages:"rus+eng") { DetectPageAlignment=true,ReadSheetNumber=true };
    if (mode != "baseline") EnableTrueOption(options,"AdaptiveOcr");
    var tokenReviewFlag = mode == "adaptive-symbols" ? typeof(Candidate).GetProperty("AdaptiveTokenReview") : null;
    if (mode == "adaptive-symbols")
    {
        if (tokenReviewFlag?.PropertyType != typeof(bool) || !tokenReviewFlag.CanRead) throw new NotSupportedException();
        EnableTrueOption(options,"AdaptiveTokenReview");
    }
    bool IsTokenReview(Candidate candidate) => Equals(tokenReviewFlag?.GetValue(candidate),true);
    if (root.StartsWith(@"\\",StringComparison.Ordinal) || !Directory.Exists(root) || new DriveInfo(Path.GetPathRoot(root)!).DriveType == DriveType.Network || PathContainsReparse(root)) throw new InvalidDataException();
    var labels=JsonSerializer.Deserialize<Manifest>(File.ReadAllText(args[0]),json);
    if (labels?.Schema!=1 || labels.Cases is null || labels.Cases.Length is <1 or >1000) throw new InvalidDataException();
    string[] groups=["synthetic","real"];
    string[] categories=["vector","clean-scan","archive","skewed","rotated","nonstandard","multipage","designation","unreadable","outline","damaged","negative"];
    var docs=new List<(string Path,Label L)>();
    var files=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    using var fingerprint=IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    progress?.Begin(RunProgress.Stage.Validate, labels.Cases.Length);
    foreach(var l in labels.Cases)
    {
        cancel.Token.ThrowIfCancellationRequested();
        var validationStarted = progress is not null ? Stopwatch.GetTimestamp() : 0L;
        // Flat local folders by design: no UNC, traversal, junctions or recursively discovered workplace files.
        if (l is null || string.IsNullOrWhiteSpace(l.File)||l.File!=Path.GetFileName(l.File)||
            l.File.IndexOfAny(Path.GetInvalidFileNameChars())>=0||!l.File.EndsWith(".pdf",StringComparison.OrdinalIgnoreCase)||
            !groups.Contains(l.Group)||!categories.Contains(l.Category)||l.Page<1||
            (l.Designation is null && l.Name is null && l.Status is null)||
            (l.Status is not (null or "Ready" or "Review" or "Missing" or "Error"))||
            l.Designation?.Length>2048||l.Name?.Length>4096||
            l.DesignationBox is {IsValid:false}||l.NameBox is {IsValid:false}||!files.Add(l.File)) throw new InvalidDataException();
        string file=Path.Combine(root,l.File);

        if ((File.GetAttributes(file)&FileAttributes.ReparsePoint)!=0) throw new InvalidDataException();
        using var s=File.OpenRead(file);
        fingerprint.AppendData(SHA256.HashData(s));
        fingerprint.AppendData(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(l)));
        docs.Add((file,l));
        progress?.Complete(Stopwatch.GetElapsedTime(validationStarted).TotalMilliseconds);
    }

    if (args.Length==6 && File.Exists(args[5])) throw new IOException("pair file exists");
    if (backend!="cpu") {
        var match=OcrGpuAdapters.Enumerate().Where(a=>string.Equals(a.Name,backend,StringComparison.OrdinalIgnoreCase)).ToArray();
        if (match.Length!=1) throw new NotSupportedException();
        options=options with { UseGpu=true,GpuAdapterName=match[0].Name }; backend=match[0].Name;
    }
    var analyzer=new DrawingAnalyzer(); // no DiagnosticLog / external output
    var rows=new Observation[docs.Count];
    var signatures=new byte[docs.Count][];
    double? firstResultSinceProcessStart = null;
    using var processClock=Process.GetCurrentProcess();
    var startedUtc=processClock.StartTime.ToUniversalTime();
    var firstProfile=new OcrPerformanceProfile();
    progress?.Begin(RunProgress.Stage.Cold, docs.Count);
    var firstPass=Stopwatch.StartNew();
    for (int pass=0;pass<=passes;pass++)
    {
        if (pass > 0) progress?.Begin(RunProgress.Stage.Warm, docs.Count, pass, passes);
        using var phaseProfile=pass==0?firstProfile.Activate():null;
        for(int i=0;i<docs.Count;i++)
        {
            cancel.Token.ThrowIfCancellationRequested();
            var (file,l)=docs[i];
            long then=Stopwatch.GetTimestamp();
            var result=analyzer.Analyze(file,options,cancel.Token);
            double ms=Stopwatch.GetElapsedTime(then).TotalMilliseconds;
            firstResultSinceProcessStart ??= (DateTime.UtcNow-startedUtc).TotalMilliseconds;
            if (result.OcrGpuFellBackToCpu) throw new NotSupportedException("provider fallback");
            // Compare all candidates' visible fields and order, not just primary accuracy.
            var sig=SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(new { result.Status,result.PageCount,
                result.Candidates.Count, Candidates=result.Candidates.Select(c=>new {c.Designation,c.Name,c.Page,c.Turn,c.SheetNumber,c.Regions,c.Verified,TokenReview=IsTokenReview(c)}) }));
            var primary=result.Candidates.Count==1 ? result.Candidates[0] : null;
            if (pass==0)
            {
                signatures[i]=sig;
                rows[i]=new(i,l.Group,l.Category,result.Status.ToString(),l.Status,result.Candidates.Count,
                    Measures.Score(l.Designation,primary?.Designation??""),Measures.Score(l.Name,primary?.Name??""),
                    Measures.IoU(l.DesignationBox,primary?.Page==l.Page?primary.Regions.Designation:null),
                    Measures.IoU(l.NameBox,primary?.Page==l.Page?primary.Regions.Name:null),ms,new double[passes],
                    primary?.OcrConfidence is double score && double.IsFinite(score) ? score : null,
                    tokenReviewFlag is null ? null : result.Candidates.Any(IsTokenReview));
            }
            else
            {
                if (!sig.SequenceEqual(signatures[i])) throw new InvalidDataException("nondeterministic output");
                rows[i].WarmMs[pass-1]=ms;
            }
            progress?.Complete(ms,result.Status == RecognitionStatus.Error);
        }
        if(pass==0) firstPass.Stop();
    }
    var groupSummary=rows.GroupBy(x=>x.Group).ToDictionary(g=>g.Key,g=>new {
        all=Measures.Summary(g), categories=g.GroupBy(x=>x.Category).ToDictionary(c=>c.Key,c=>Measures.Summary(c))
    });
    using var process=Process.GetCurrentProcess(); process.Refresh();
    using var core=File.OpenRead(typeof(DrawingAnalyzer).Assembly.Location);
    var summary=new { schema=1, mode, backend, coreAssemblySha256=Convert.ToHexString(SHA256.HashData(core)), warmPasses=passes, cases=rows.Length,
        firstDocumentMs=rows[0].FirstMs, firstPassMs=firstPass.Elapsed.TotalMilliseconds,
        processPeakWorkingSetBytes=process.PeakWorkingSet64, peakVramBytes=(long?)null,
        processStartToFirstObservationMs=firstResultSinceProcessStart, firstPassModelInitMs=firstProfile.Milliseconds("SessionInit"),
        firstPassOnnxCalls=firstProfile.OnnxCalls,
        firstPassFocusedRecoveryWork=ReadWork(firstProfile,"FocusedRecovery"),
        firstPassTokenEvidenceWork=ReadWork(firstProfile,"TokenEvidence"),
        desktopStartupMs=(double?)null, groups=groupSummary };
    if (args.Length==6)
    {
        // Includes a digest of local evidence only for pairing; never upload this private file.
        using var stream=new FileStream(args[5],FileMode.CreateNew,FileAccess.Write,FileShare.None);
        JsonSerializer.Serialize(stream,new Pair(2,mode,backend,Convert.ToHexString(fingerprint.GetHashAndReset()),rows),json);
    }
    Console.WriteLine(JsonSerializer.Serialize(summary,json)); return 0;
}
catch(OperationCanceledException) { progress?.Stop(cancelled:true); Console.Error.WriteLine("quality: cancelled"); return 3; }
catch(Exception e) when (e is not OutOfMemoryException) {
    progress?.Stop(cancelled:false);
    // Don't print exception.Message: it can contain a document name, path or OCR text.
    Console.Error.WriteLine($"quality: {e.GetType().Name}; HRESULT=0x{unchecked((uint)e.HResult):X8}. Check local inputs, provider, mode and fresh pair-file paths."); return 1;
}
static object? ReadWork(OcrPerformanceProfile profile, string stage)
{
    // Older pinned binaries have no optional scope counters. Distinguish that from
    // an instrumented run that attempted zero focused callbacks.
    var method=typeof(OcrPerformanceProfile).GetMethod("WorkSummary",[typeof(string)]);
    if (method is null) return null;
    var m=method.Invoke(profile,[stage]);
    var type=m?.GetType();
    if (type?.GetProperty("Calls")?.GetValue(m) is not int calls ||
        type.GetProperty("OnnxCalls")?.GetValue(m) is not int onnxCalls ||
        type.GetProperty("ElapsedMilliseconds")?.GetValue(m) is not long elapsedMs)
        throw new NotSupportedException();
    return new { calls, onnxCalls, elapsedMs };
}
static void EnableTrueOption(RecognitionOptions options, string name)
{
    var flag=typeof(RecognitionOptions).GetProperty(name);
    if (flag?.PropertyType != typeof(bool) || !flag.CanRead || !flag.CanWrite) throw new NotSupportedException();
    flag.SetValue(options,true);
    if (!Equals(flag.GetValue(options),true)) throw new InvalidOperationException();
}
static bool PathContainsReparse(string directory)
{
    for (DirectoryInfo? d = new(directory); d is not null; d=d.Parent)
        if ((d.Attributes & FileAttributes.ReparsePoint) != 0) return true;
    return false;
}