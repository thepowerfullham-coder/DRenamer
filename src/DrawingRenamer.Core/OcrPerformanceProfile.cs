using System.Diagnostics;

namespace DrawingRenamer;

// Optional diagnostics for the synchronous benchmark only. No inputs or OCR text are recorded.
public sealed class OcrPerformanceProfile
{
    [ThreadStatic] private static OcrPerformanceProfile? current;
    private readonly Dictionary<string, long> totals = new();
    private readonly Dictionary<int, (int Count, long Ticks)> widths = new();
    private readonly Dictionary<string, (int Calls, int OnnxCalls, long Ticks)> work = new();
    private int onnxCalls;

    public readonly record struct WorkMeasurement(int Calls, int OnnxCalls, long ElapsedMilliseconds);

    public IDisposable Activate()
    {
        var scope = new Activation(current);
        current = this;
        return scope;
    }

    internal static TimingScope Measure(string stage, int width = 0) =>
        current is { } profile ? new(profile, stage, width, Stopwatch.GetTimestamp()) : default;

    // Internal literal stage names only. This scope measures attempted work, not accepted OCR evidence.
    internal static WorkScope MeasureWork(string stage) => current is { } profile
        ? new(profile, stage, profile.onnxCalls, Stopwatch.GetTimestamp()) : default;

    public WorkMeasurement WorkSummary(string stage)
    {
        var summary = work.GetValueOrDefault(stage);
        return new(summary.Calls, summary.OnnxCalls, AsMilliseconds(summary.Ticks));
    }

    public long Milliseconds(string stage) => AsMilliseconds(totals.GetValueOrDefault(stage));
    public int OnnxCalls => onnxCalls;
    // Immutable diagnostic snapshot only; no work is added to the unprofiled OCR path.
    public IReadOnlyList<(int Width, int Count)> OnnxInputWidthCounts =>
        widths.OrderBy(x => x.Key).Select(x => (x.Key, x.Value.Count)).ToArray();
    public int WidthCount => widths.Count;
    public int Width320Calls => widths.GetValueOrDefault(320).Count;
    public long Width320Milliseconds => AsMilliseconds(widths.GetValueOrDefault(320).Ticks);
    public int MinWidth => widths.Count == 0 ? 0 : widths.Keys.Min();
    public int MaxWidth => widths.Count == 0 ? 0 : widths.Keys.Max();

    private static long AsMilliseconds(long ticks) => (long)Math.Round(ticks * 1000d / Stopwatch.Frequency);

    private sealed class Activation(OcrPerformanceProfile? previous) : IDisposable
    {
        public void Dispose() => current = previous;
    }

    internal readonly struct WorkScope(OcrPerformanceProfile? profile, string stage, int before, long started) : IDisposable
    {
        public void Dispose()
        {
            if (profile is null) return;
            var old = profile.work.GetValueOrDefault(stage);
            profile.work[stage] = (old.Calls + 1, old.OnnxCalls + profile.onnxCalls - before,
                old.Ticks + Stopwatch.GetTimestamp() - started);
        }
    }

    internal readonly struct TimingScope(OcrPerformanceProfile? profile, string stage, int width, long started) : IDisposable
    {
        public void Dispose()
        {
            if (profile is null) return;
            var elapsed = Stopwatch.GetTimestamp() - started;
            profile.totals[stage] = profile.totals.GetValueOrDefault(stage) + elapsed;
            if (width > 0)
            {
                profile.onnxCalls++;
                var old = profile.widths.GetValueOrDefault(width);
                profile.widths[width] = (old.Count + 1, old.Ticks + elapsed);
            }
        }
    }
}
