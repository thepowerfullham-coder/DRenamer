using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using DrawingRenamer;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

internal static partial class BatchShapeLab
{
    // Same NCHW tensors for every shape: the only difference is stacking independent rows.
    // Diagnostic only; no PDFs, user settings or real OCR text enter this tool.
    private const int Rows = 8, H = 48, Repeats = 5;
    private static readonly double[] Gates = [.35, .65, .75, .80, .92, .97];
    private static bool CrossesGate(double x, double y) => Gates.Any(g => (x < g) != (y < g));
    private static readonly int[] Widths = [320, 543];
    private static readonly int[] Batches = [1, 4, 8];
    // 5x7 bitmap glyphs. Do not equate exact parity on synthetic digits with sheet-level accuracy.
    private static readonly int[][] Font =
    [
        [14,17,19,21,25,17,14], [4,12,4,4,4,4,14], [14,17,1,2,4,8,31],
        [30,1,1,14,1,1,30], [2,6,10,18,31,2,2], [31,16,16,30,1,1,30],
        [6,8,16,30,17,17,14], [31,1,2,4,8,8,8], [14,17,17,14,17,17,14],
        [14,17,17,15,1,2,12]
    ];
    private sealed record Decoded(int[] Tokens, double Confidence);
    private sealed record Trial(Decoded[] Rows, double RunMs, double WallMs);
    public static int Run(string[] args)
    {
        try
        {
            if (args is ["--probe", var adapter]) return Probe(adapter);
            if (args.Length != 1)
            {
                Console.WriteLine("Usage: --shape-lab --describe | --cpu | \"exact DXGI adapter name\""); return 2;
            }
            var describe = args[0] == "--describe";
            OcrGpuAdapter? device = null;
            if (!describe && args[0] != "--cpu")
            {
                var hits = OcrGpuAdapters.Enumerate().Where(a => string.Equals(a.Name, args[0], StringComparison.OrdinalIgnoreCase)).ToArray();
                if (hits.Length != 1) { Console.WriteLine("Adapter missing or ambiguous."); return 2; }
                device = hits[0];
            }
            Console.WriteLine("DRenamer synthetic equal-width shape lab v1. Eight fabricated rows; not an end-to-end OCR benchmark.");
            Console.WriteLine($"ORT={OrtEnv.Instance().GetVersionString()}; repeats={Repeats}; rowsPerTrial={Rows}; adapter={device?.Name ?? "none"}; index={device?.DxgiIndex.ToString() ?? "-"}");
            var failures = 0;
            foreach (var lang in new[] { "eslav", "en" })
            {
                var model = Path.Combine(AppContext.BaseDirectory, "ppocr", $"{lang}_PP-OCRv5_rec_mobile.onnx");
                using (var stream = File.OpenRead(model))
                    Console.WriteLine($"model={lang}; sha256={Convert.ToHexString(SHA256.HashData(stream))}");
                var cpuBaseline = new Dictionary<int,Decoded[]>();
                foreach (var gpu in device == null ? new[] { false } : new[] { false, true })
                {
                    using var options = new SessionOptions { IntraOpNumThreads = 2 };
                    if (gpu)
                    {
                        options.EnableMemoryPattern = false;
                        options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
                        options.AppendExecutionProvider_DML(device!.DxgiIndex);
                    }
                    var init = Stopwatch.StartNew();
                    using var session = new InferenceSession(model, options);
                    init.Stop();
                    var inputName = session.InputNames.Single();
                    var inp = session.InputMetadata[inputName];
                    var outp = session.OutputMetadata[session.OutputNames.Single()];
                    Console.WriteLine($"requestedEP={(gpu ? "DML" : "CPU")}; input={string.Join(",", inp.Dimensions)}; output={string.Join(",", outp.Dimensions)}; symbols={string.Join(",", inp.SymbolicDimensions)}; sessionInitMs={F(init.Elapsed.TotalMilliseconds)}");
                    if (describe) continue;
                    if (inp.Dimensions.Length != 4 || inp.Dimensions[1] != 3 || (inp.Dimensions[2] > 0 && inp.Dimensions[2] != H))
                        throw new InvalidDataException("Unexpected recognition model input layout.");
                    foreach (var width in Widths)
                    {
                        var rows = Enumerable.Range(0, Rows).Select(i => Render(i, width)).ToArray();
                        var nextBatches = Batches.Where(n => inp.Dimensions[0] < 1 || inp.Dimensions[0] == n).ToArray();
                        if (!nextBatches.Contains(1)) throw new InvalidDataException("Missing batch=1 reference.");
                        var batches = nextBatches.ToDictionary(n=>n,n=>Stack(rows,n,width,inputName));
                        var epBaseline = Observe(session,batches[1],1).Rows;
                        if (!gpu) cpuBaseline[width] = epBaseline;
                        var refRows = cpuBaseline[width];
                        var distinct = epBaseline.Select(r=>string.Join(",",r.Tokens)).Distinct().Count();
                        var nonempty = epBaseline.Count(r=>r.Tokens.Length > 0);
                        Console.WriteLine($"width={width}; signalRows={nonempty}/{Rows}; distinctSequences={distinct}; supportedBatches={string.Join(",",nextBatches)}");
                        if (nonempty != Rows || distinct < 2) { Console.WriteLine("ERROR: insufficient synthetic OCR signal."); failures++; }
                        var runTimes = nextBatches.ToDictionary(n=>n,_=>new List<double>());
                        var wallTimes = nextBatches.ToDictionary(n=>n,_=>new List<double>());
                        var mismatches = nextBatches.ToDictionary(n=>n,_=>0);
                        var thresholdChanged = nextBatches.ToDictionary(n=>n,_=>0);
                        var confDelta = nextBatches.ToDictionary(n=>n,_=>0d);
                        for (var phase = -1; phase < Repeats; ++phase)
                        {
                            // Exclude the first full round; rotate shape order afterwards.
                            for (var j=0; j<nextBatches.Length; ++j)
                            {
                                int n=nextBatches[(j+phase+1)%nextBatches.Length];
                                var t=Observe(session,batches[n],n);
                                for (var i=0;i<Rows;i++)
                                {
                                    var x=t.Rows[i]; var y=refRows[i];
                                    if(!x.Tokens.AsSpan().SequenceEqual(y.Tokens)) mismatches[n]++;
                                    if(CrossesGate(x.Confidence, y.Confidence)) thresholdChanged[n]++;
                                    confDelta[n]=Math.Max(confDelta[n],Math.Abs(x.Confidence-y.Confidence));
                                }
                                if(phase >= 0) {runTimes[n].Add(t.RunMs); wallTimes[n].Add(t.WallMs);}
                            }
                        }
                        foreach(var n in nextBatches)
                        {
                            Console.WriteLine($"width={width}; batch={n}; cpuRefSequenceMismatches={mismatches[n]}; cpuRefThresholdRows={thresholdChanged[n]}; maxAbsMeanConfidenceDelta={F(confDelta[n],"0.0000000")}; eightRowsRunMsP50={F(Q(runTimes[n],.5))}; eightRowsRunMsP95={F(Q(runTimes[n],.95))}; eightRowsWallMsP50={F(Q(wallTimes[n],.5))}; processPeakWorkingSetMiB={ProcessPeak()}");
                            if(mismatches[n] != 0 || thresholdChanged[n] != 0) failures++;
                        }
                    }
                }
            }
            Console.WriteLine(describe ? "Metadata only; no recognizer trial." : failures == 0 ? "SyntheticParity: pass" : "SyntheticParity: fail");
            return failures == 0 ? 0 : 5;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.WriteLine($"ERROR: {ex.GetType().Name}; HRESULT=0x{unchecked((uint)ex.HResult):X8}; results incomplete.");
            return 1;
        }
    }

    private static float[] Render(int id, int width)
    {
        const int chars = 8, scale = 5;
        var row = new float[3 * H * width]; var pixels = new bool[H * width];
        for (var i=0;i<chars;i++)
        {
            var glyph=Font[(id+i*3)%10];
            for(var y=0;y<7;y++) for(var x=0;x<5;x++)
                if((glyph[y] & (1<<(4-x))) != 0)
                    for(var dy=0;dy<scale;dy++) for(var dx=0;dx<scale;dx++)
                        pixels[(6+y*scale+dy)*width + 6+i*30+x*scale+dx]=true;
        }
        // Match signed normalization: white +1, black -1, unchanged zero right padding.
        for(int ch=0;ch<3;ch++) for(int y=0;y<H;y++) for(int x=0;x<246;x++)
            row[(ch*H+y)*width+x] = pixels[y*width+x] ? -1f : 1f;
        return row;
    }
    private static List<NamedOnnxValue[]> Stack(float[][] rows, int batch, int width, string name)
    {
        var list = new List<NamedOnnxValue[]>();
        for(int a=0;a<rows.Length;a+=batch)
        {
            var tensor=new DenseTensor<float>([batch,3,H,width]);
            for(int i=0;i<batch;i++) rows[a+i].AsSpan().CopyTo(tensor.Buffer.Span.Slice(i*rows[a+i].Length));
            list.Add([NamedOnnxValue.CreateFromTensor(name,tensor)]);
        }
        return list;
    }
    private static Trial Observe(InferenceSession session,List<NamedOnnxValue[]> inputs,int batch)
    {
        var rows=new List<Decoded>(Rows); var runMs=0d; var wall=Stopwatch.StartNew();
        foreach(var input in inputs)
        {
            var start=Stopwatch.GetTimestamp();
            using var output=session.Run(input);
            runMs+=Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            var t=output.Single().AsTensor<float>(); var d=t.Dimensions;
            if(d.Length != 3 || d[0]!=batch || d[1]<1 || d[2]<2) throw new InvalidDataException("Unexpected batched CTC output.");
            var v=t.ToArray();
            for(int r=0;r<batch;r++)
            {
                var ids=new List<int>(); double sum=0; int prev=0;
                for(int time=0;time<d[1];time++)
                {
                    int offset=(r*d[1]+time)*d[2], best=0;
                    for(int i=1;i<d[2];i++) if(v[offset+i]>v[offset+best]) best=i;
                    if(!float.IsFinite(v[offset+best])) throw new InvalidDataException("Nonfinite CTC output.");
                    if(best!=0 && best!=prev) {ids.Add(best);sum+=v[offset+best];}
                    prev=best;
                }
                rows.Add(new(ids.ToArray(),ids.Count==0?0:sum/ids.Count));
            }
        }
        wall.Stop(); return new(rows.ToArray(),runMs,wall.Elapsed.TotalMilliseconds);
    }
    private static string F(double n,string style="0.00")=>n.ToString(style,CultureInfo.InvariantCulture);
    private static double Q(IEnumerable<double> xs,double q) { var values=xs.Order().ToArray(); return values[Math.Max(0,(int)Math.Ceiling(q*values.Length)-1)]; }
    private static long ProcessPeak(){using var p=Process.GetCurrentProcess();return p.PeakWorkingSet64/1048576;}
}