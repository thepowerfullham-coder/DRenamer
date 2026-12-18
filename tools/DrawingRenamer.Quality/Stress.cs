using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using DrawingRenamer;

namespace Quality;

internal static class Stress
{
    // Bounded synthetic-only scheduling probe: never used by the desktop app.
    public static int Run(string root, string mode, CancellationToken stop)
    {
        if (mode is not ("baseline" or "adaptive")) throw new ArgumentException();
        var options = new RecognitionOptions(Languages:"rus+eng") { ReadSheetNumber=true, DetectPageAlignment=true };
        if (mode == "adaptive")
        {
            var flag=typeof(RecognitionOptions).GetProperty("AdaptiveOcr");
            if (flag?.PropertyType!=typeof(bool)||!flag.CanWrite) throw new NotSupportedException();
            flag.SetValue(options,true);
        }
        var docs = new[]{"scan-form1.pdf","scan-rotated.pdf","low-contrast-quality.pdf","unreadable-quality.pdf"}
            .Select(f=>Path.Combine(root,f)).ToArray();
        static byte[] Hash(string f) { using var s=File.OpenRead(f); return SHA256.HashData(s); }
        var contents=docs.Select(Hash).ToArray();
        string Run(int i,CancellationToken t)
        {
            var result=new DrawingAnalyzer().Analyze(docs[i],options,t);
            if(result.Status==RecognitionStatus.Error) throw new InvalidDataException();
            // Values never leave this process; equality includes status and list order.
            return Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(
                new {result.Status,result.PageCount,Candidates=result.Candidates.Select(c=>new {c.Designation,c.Name,c.SheetNumber,c.Page,c.Turn,c.Verified,c.Regions})})));
        }
        var reference=Enumerable.Range(0,docs.Length).Select(i=>Run(i,stop)).ToArray();
        using var p=Process.GetCurrentProcess();
        p.Refresh(); var rssStart=p.WorkingSet64;
        var elapsed=Stopwatch.StartNew();
        var results=new string[docs.Length*2];
        Parallel.For(0,results.Length,new ParallelOptions{MaxDegreeOfParallelism=2,CancellationToken=stop},
            i=>results[i]=Run(i%docs.Length,stop));
        elapsed.Stop();
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(stop);
        using var started=new ManualResetEventSlim();
        var cancelled=Task.Run(()=>
        {
            started.Set();
            try { Run(2,linked.Token); return false; }
            catch(OperationCanceledException) when(linked.IsCancellationRequested) { return true; }
        });
        started.Wait(stop);
        // Deliberately allow an active native/managed read to start; no preemption promise for synchronous native work.
        if (stop.WaitHandle.WaitOne(15)) stop.ThrowIfCancellationRequested();
        var cancelClock=Stopwatch.StartNew(); linked.Cancel();
        var wasCancelled=cancelled.GetAwaiter().GetResult(); cancelClock.Stop();
        var stable=results.Where((sig,i)=>sig!=reference[i%docs.Length]).Count()==0;
        var unchanged=docs.Select(Hash).Zip(contents).All(x=>x.First.SequenceEqual(x.Second));
        p.Refresh();
        Console.WriteLine(JsonSerializer.Serialize(new{mode,syntheticCases=docs.Length,maxConcurrency=2,
            concurrentCalls=results.Length,stableAgainstSerial=stable,sourceBytesUnchanged=unchanged,
            concurrentWallMs=elapsed.Elapsed.TotalMilliseconds,cancellationObserved=wasCancelled,cancelReturnMs=cancelClock.Elapsed.TotalMilliseconds,
            workingSetAfterSerialBytes=rssStart,workingSetAfterProbeBytes=p.WorkingSet64,
            processPeakWorkingSetBytes=p.PeakWorkingSet64,peakVramBytes=(long?)null}));
        return stable && unchanged && wasCancelled ? 0 : 4;
    }
}
