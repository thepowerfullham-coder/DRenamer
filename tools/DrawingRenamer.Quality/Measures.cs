using System.Text;
using DrawingRenamer;

namespace Quality;

internal record Label(string File, string Group, string Category, string? Designation, string? Name,
    int Page = 1, Area? DesignationBox = null, Area? NameBox = null, string? Status = null);

internal record Manifest(int Schema, Label[] Cases);
internal record Field(bool Exact, int CharacterErrors, int ReferenceCharacters, int WordErrors, int ReferenceWords);
internal record Observation(int Index, string Group, string Category, string Status, string? ExpectedStatus, int Candidates,
    Field? D, Field? N, double? DIoU, double? NIoU, double FirstMs, double[] WarmMs, double? RawOcrScore, bool? TokenReview = null);
internal record Pair(int Schema, string Mode, string Backend, string Fingerprint, Observation[] Cases);

internal static class Measures
{
    internal static bool ComparableModes(string left, string right) =>
        (left,right) is ("baseline","adaptive") or ("adaptive","adaptive-symbols");

    internal static Field? Score(string? expected, string actual)
    {
        if (expected is null) return null;
        // Exact deliberately does not casefold, convert homoglyphs, trim, or remove punctuation.
        var rc = expected.EnumerateRunes().ToArray(); var ac = actual.EnumerateRunes().ToArray();
        var rw = expected.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var aw = actual.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        return new(expected == actual, Edit(rc, ac), rc.Length, Edit(rw, aw), rw.Length);
    }

    private static int Edit<T>(T[] a, T[] b)
    {
        int[] row = Enumerable.Range(0, b.Length + 1).ToArray();
        for (int i = 0; i < a.Length; ++i)
        {
            int diagonal = row[0]; row[0] = i + 1;
            for (int j = 0; j < b.Length; ++j)
            {
                int old = row[j + 1];
                row[j + 1] = Math.Min(Math.Min(row[j] + 1, old + 1),
                    diagonal + (EqualityComparer<T>.Default.Equals(a[i], b[j]) ? 0 : 1));
                diagonal = old;
            }
        }
        return row[^1];
    }

    internal static double? IoU(Area? expected, Area? actual)
    {
        if (expected is not { IsValid: true } e) return null;
        if (actual is not { IsValid: true } a) return 0;
        var ix = Math.Max(0, Math.Min(e.Right, a.Right) - Math.Max(e.X, a.X));
        var iy = Math.Max(0, Math.Min(e.Bottom, a.Bottom) - Math.Max(e.Y, a.Y));
        var intersection = ix * iy;
        return intersection / (e.Width * e.Height + a.Width * a.Height - intersection);
    }

    internal static bool Wrong(Observation o) => o.D is { Exact: false } || o.N is { Exact: false };
    internal static bool WrongReady(Observation o) => o.Status == "Ready" && (Wrong(o) ||
        (o.ExpectedStatus is "Error" or "Missing"));
    internal static double? Rate(long n, long d) => d == 0 ? null : (double)n / d;
    internal static double? Percentile(IEnumerable<double> values, double p)
    {
        var sorted = values.Order().ToArray();
        return sorted.Length == 0 ? null : sorted[(int)Math.Ceiling(p * sorted.Length)-1];
    }
    private static object Stats(IEnumerable<Field?> xs)
    {
        var a = xs.OfType<Field>().ToArray();
        return new { labeled = a.Length, exact = a.Count(x=>x.Exact), exactRate = Rate(a.Count(x=>x.Exact), a.Length),
            cer = Rate(a.Sum(x=>(long)x.CharacterErrors), a.Sum(x=>(long)x.ReferenceCharacters)),
            wer = Rate(a.Sum(x=>(long)x.WordErrors), a.Sum(x=>(long)x.ReferenceWords)) };
    }
    private static object Boxes(IEnumerable<double?> xs)
    {
        var a = xs.OfType<double>().ToArray();
        return new { labeled = a.Length, meanIoU = a.Length == 0 ? (double?)null : a.Average(),
            atLeastHalf = a.Count(x=>x>=.5) };
    }
    internal static object Summary(IEnumerable<Observation> rows)
    {
        var a = rows.ToArray();
        var warm = a.SelectMany(x=>x.WarmMs).ToArray();
        var ready = a.Where(x=>x.Status=="Ready").ToArray();
        var both = a.Where(x=>x.D is not null && x.N is not null).ToArray();
        return new { cases = a.Length, bothLabeled = both.Length, bothCorrect = both.Count(x=>!Wrong(x)),
            designation = Stats(a.Select(x=>x.D)), name = Stats(a.Select(x=>x.N)),
            statusCounts = a.GroupBy(x=>x.Status).ToDictionary(g=>g.Key,g=>g.Count()),
            statusLabeled = a.Count(x=>x.ExpectedStatus is not null),
            statusCorrect = a.Count(x=>x.ExpectedStatus == x.Status),
            readyWrong = ready.Count(WrongReady), readyWithBothLabels = ready.Count(x=>x.D is not null && x.N is not null),
            fieldsNeedingCorrection = a.Sum(x=>(x.D is { Exact:false }?1:0)+(x.N is { Exact:false }?1:0)),
            highScoreThreshold = .90, highScoreWithBothLabels = both.Count(x=>x.RawOcrScore >= .90),
            highScoreWrong = a.Count(x=>x.RawOcrScore >= .90 && Wrong(x)),
            symbolReviewAssessed = a.Count(x=>x.TokenReview is not null),
            documentsFlaggedForSymbolReview = a.Any(x=>x.TokenReview is not null)
                ? (int?)a.Count(x=>x.TokenReview == true) : null,
            manualEditsObserved = (int?)null,
            singleCandidate = a.Count(x=>x.Candidates==1),
            designationBox = Boxes(a.Select(x=>x.DIoU)), nameBox = Boxes(a.Select(x=>x.NIoU)),
            warmSamples = warm.Length, warmP50Ms = Percentile(warm,.5), warmP95Ms = Percentile(warm,.95),
            sequentialWarmDocsPerSecond = warm.Sum() <= 0 ? (double?)null : 1000*warm.Length/warm.Sum() };
    }
}