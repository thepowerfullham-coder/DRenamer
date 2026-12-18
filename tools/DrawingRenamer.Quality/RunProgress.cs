using System.Diagnostics;
using System.Globalization;

namespace Quality;

// The benchmark's timing/result output remains JSON. Optional progress goes to stderr, with
// only phase/pass ordinals and work counts; even the document currently being read is not named.
internal sealed class RunProgress(TextWriter output)
{
    internal enum Stage { Validate, Cold, Warm }

    private readonly Queue<double> recentMilliseconds = new(8);
    private Stage? stage;
    private int pass, passes, total, finished, errors;
    private long started, lastOutput;

    internal void Begin(Stage next, int documents, int passNumber = 1, int passCount = 1)
    {
        if (stage != next)
        {
            recentMilliseconds.Clear();
            errors = 0;
            started = Stopwatch.GetTimestamp();
        }
        stage = next;
        pass = passNumber;
        passes = passCount;
        total = documents;
        finished = 0;
        Print("running");
    }

    internal void Complete(double milliseconds, bool error = false)
    {
        ++finished;
        if (error) ++errors;
        if (recentMilliseconds.Count == 8) recentMilliseconds.Dequeue();
        recentMilliseconds.Enqueue(milliseconds);
        // Keep progress visible without adding a console write to every measured document.
        if (finished == total || Stopwatch.GetElapsedTime(lastOutput).TotalSeconds >= 1)
            Print(finished == total ? "pass-complete" : "running");
    }

    internal void Stop(bool cancelled)
    {
        if (stage is not null) Print(cancelled ? "cancelled" : "failed");
    }

    private void Print(string state)
    {
        lastOutput = Stopwatch.GetTimestamp();
        int remaining = (passes - pass) * total + total - finished;
        var eta = state is "failed" or "cancelled" || remaining != 0 && recentMilliseconds.Count < 3
            ? "unknown"
            : remaining == 0 ? "0" : Format(Math.Ceiling(remaining * recentMilliseconds.Average() / 1000));
        string elapsed = Format(Stopwatch.GetElapsedTime(started, lastOutput).TotalSeconds);
        // The last failed/cancelled line describes work through the most recent completed ordinal.
        output.WriteLine($"quality-progress phase={stage?.ToString().ToLowerInvariant()} state={state} " +
            $"pass={pass}/{passes} finished={finished}/{total} errors={errors} remaining={remaining} elapsed_s={elapsed} eta_s={eta}");
    }

    private static string Format(double value) => value.ToString("0.#", CultureInfo.InvariantCulture);
}
