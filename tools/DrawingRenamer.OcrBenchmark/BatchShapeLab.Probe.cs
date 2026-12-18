using System.Diagnostics;
using System.Text.Json;
using DrawingRenamer;
using Microsoft.ML.OnnxRuntime;

internal static partial class BatchShapeLab
{
    // One opt-in probe for an exact, frequent production input. Do not rewrite ONNX or resize input.
    // Timing and profiling use separate sessions; ORT node profiling is NOT a GPU event timeline.
    private static int Probe(string adapterName)
    {
        var devices = OcrGpuAdapters.Enumerate().Where(x=>x.Name.Equals(adapterName,StringComparison.OrdinalIgnoreCase)).ToArray();
        if (devices.Length != 1) { Console.WriteLine("Adapter missing or ambiguous."); return 2; }
        var adapter=devices[0];
        var model=Path.Combine(AppContext.BaseDirectory,"ppocr","eslav_PP-OCRv5_rec_mobile.onnx");
        const int width=320;
        var rows=Enumerable.Range(0,Rows).Select(i=>Render(i,width)).ToArray();
        using var baselineOptions=new SessionOptions{ IntraOpNumThreads=2 };
        using var baseline=new InferenceSession(model,baselineOptions);
        var name=baseline.InputNames.Single();
        var symbols=baseline.InputMetadata[name].SymbolicDimensions;
        if(symbols.Length!=4 || string.IsNullOrWhiteSpace(symbols[0]) || string.IsNullOrWhiteSpace(symbols[3]) ||
           symbols[0]==symbols[3] || symbols.Take(4).Count(s=>s==symbols[0])!=1 ||
           symbols.Take(4).Count(s=>s==symbols[3])!=1)
            throw new InvalidDataException("This probe needs separate named N and W.");
        var inputs=Stack(rows,1,width,name);
        var reference=Observe(baseline,inputs,1).Rows;
        if(reference.Any(r=>r.Tokens.Length==0) || reference.Select(r=>string.Join(",",r.Tokens)).Distinct().Count()<2)
            throw new InvalidDataException("Insufficient synthetic OCR signal.");
        Console.WriteLine($"DRenamer eslav shape specialization probe: N=1,H=48,W=320; ORT={OrtEnv.Instance().GetVersionString()}; adapter={adapter.Name}; index={adapter.DxgiIndex}; synthetic only.");
        var failures=0;
        var modes=new[]{ "dynamic","pinned-NW" };
        var times=modes.ToDictionary(mode=>mode,_=>new List<double>());
        var initTime=new Dictionary<string,double>();
        var sessions=new Dictionary<string,InferenceSession>();
        try
        {
            foreach(var mode in modes)
            {
                using var opt=Opts(mode);
                var sw=Stopwatch.StartNew();
                sessions.Add(mode,new InferenceSession(model,opt));
                initTime[mode]=sw.Elapsed.TotalMilliseconds;
            }
            for(int phase=-1;phase<Repeats;phase++)
                foreach(var mode in (phase%2==0?modes:modes.Reverse()))
                {
                    var r=Observe(sessions[mode],inputs,1);
                    failures+=BadRows(reference,r.Rows);
                    if(phase>=0) times[mode].Add(r.RunMs);
                }
        }
        finally { foreach(var s in sessions.Values) s.Dispose(); }
        foreach(var mode in modes)
        {
            Console.WriteLine($"config={mode}; sessionInitMs={F(initTime[mode])}; eightRowsRunMsP50={F(Q(times[mode],.5))}; eightRowsRunMsP95={F(Q(times[mode],.95))}");
            var prefix=Path.Combine(Path.GetTempPath(),"DRenamer-ORT-shape-"+Guid.NewGuid().ToString("N"));
            string? trace=null;
            try
            {
                using var opt=Opts(mode);
                opt.ProfileOutputPathPrefix=prefix; opt.EnableProfiling=true;
                using var diagnostic=new InferenceSession(model,opt);
                var single=inputs.Take(1).ToList();
                var result=Observe(diagnostic,single,1);
                failures+=BadRows([reference[0]],result.Rows);
                trace=diagnostic.EndProfiling();
                var full=Path.GetFullPath(trace);
                if(!full.StartsWith(Path.GetFullPath(prefix)+"_",StringComparison.OrdinalIgnoreCase) || !full.EndsWith(".json",StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Unexpected trace location.");
                using var file=File.OpenRead(full);
                using var profile=JsonDocument.Parse(file);
                var events=new Dictionary<string,int>(StringComparer.Ordinal);
                foreach(var evt in profile.RootElement.EnumerateArray())
                {
                    if(!evt.TryGetProperty("cat",out var cat)||cat.GetString()!="Node" ||
                       !evt.TryGetProperty("name",out var evName)||evName.GetString()?.EndsWith("_kernel_time",StringComparison.Ordinal)!=true ||
                       !evt.TryGetProperty("args",out var a)||!a.TryGetProperty("provider",out var prov)) continue;
                    var provider=prov.GetString();
                    if(string.IsNullOrWhiteSpace(provider))continue;
                    events[provider]=events.GetValueOrDefault(provider)+1;
                }
                Console.WriteLine($"config={mode}; providerNodeEvents={string.Join(",",events.OrderBy(e=>e.Key).Select(e=>$"{e.Key}:{e.Value}"))}");
                if(!events.Keys.Any(k=>k.Contains("Dml",StringComparison.OrdinalIgnoreCase)))
                {Console.WriteLine("ERROR: trace did not confirm a DML node."); failures++;}
            }
            finally
            {
                if(trace!=null && File.Exists(trace) && Path.GetFullPath(trace).StartsWith(Path.GetFullPath(prefix)+"_",StringComparison.OrdinalIgnoreCase) &&
                   trace.EndsWith(".json",StringComparison.OrdinalIgnoreCase)) File.Delete(trace);
            }
        }
        Console.WriteLine(failures==0?"ProbeParityAndPlacement: pass":"ProbeParityAndPlacement: fail");
        return failures==0?0:5;

        SessionOptions Opts(string mode)
        {
            var o=new SessionOptions{ IntraOpNumThreads=2, EnableMemoryPattern=false, ExecutionMode=ExecutionMode.ORT_SEQUENTIAL };
            try
            {
                if(mode=="pinned-NW"){o.AddFreeDimensionOverrideByName(symbols[0],1);o.AddFreeDimensionOverrideByName(symbols[3],width);}
                o.AppendExecutionProvider_DML(adapter.DxgiIndex); return o;
            }
            catch { o.Dispose(); throw; }
        }
    }
    private static int BadRows(Decoded[] reference,Decoded[] actual)
    {
        if(reference.Length!=actual.Length)return 1;
        return actual.Where((r,i)=>!r.Tokens.AsSpan().SequenceEqual(reference[i].Tokens)||
                            CrossesGate(r.Confidence, reference[i].Confidence)).Count();
    }
}