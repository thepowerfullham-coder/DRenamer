using System.Diagnostics;

namespace DrawingRenamer;

// Narrow review of the designation in a proven upright stamp. Neither a model change
// nor a format/dictionary repair: both readings must directly contain the same glyphs.
internal sealed class OpticalStampReview(DiagnosticLog? log)
{
    internal const int BudgetMs = 3000;
    internal const int MaxTrials = 2;
    private readonly Stopwatch spent = new();
    private int trials;

    internal static LocatedTitle? Primary(IReadOnlyList<LocatedTitle> located)
    {
        var main = located.Where(l => l.Verified && IsTrustedUpright(l.Turn, l.PageFrame, l.Template)).ToArray();
        return main.Length > 0 && main.All(l => TitleLocator.SameFrame(l.Frame, main[0].Frame)) ? main[0] : null;
    }

    internal static bool IsRotatedGrid(LocatedTitle alternate, LocatedTitle primary, IReadOnlyList<Segment> lines,
        CancellationToken token)
    {
        var box = alternate.PageFrame;
        return alternate.Verified && alternate.Turn is 1 or 3 && AllowedAlternate(alternate.Template) &&
            box.Width <= primary.PageFrame.Width * .30 && box.Bottom <= primary.PageFrame.Y - .012 &&
            CrossFieldDividerEvidence.HasPairedDividers(lines, alternate.Regions, alternate.Turn, token);
    }

    internal static bool SameStamp(LocatedTitle? primary, int turn, Area? pageFrame, TitleTemplate? template) =>
        primary is not null && turn == primary.Turn && pageFrame is { } frame && AllowedPrimary(template)
        && TitleLocator.SameFrame(primary.PageFrame, frame);

    internal static bool MatchesGrid(LocatedTitle grid, Candidate reading) =>
        reading.OcrConfidence is not null && !reading.Verified && reading.Turn == grid.Turn &&
        reading.Regions.TitleBlock is { } frame && AllowedAlternate(reading.Template) &&
        TitleLocator.SameFrame(grid.PageFrame, frame);

    internal static bool IsTrustedUpright(int turn, Area? pageFrame, TitleTemplate? template) =>
        turn == 0 && AllowedPrimary(template) && pageFrame is { IsValid: true, Width: >= .48, Right: >= .90, Bottom: >= .93 };

    internal static Candidate? AgreedDirectDesignation(Candidate fitted, IReadOnlyList<Candidate> previous)
    {
        if (fitted.Verified || fitted.PreviewOnlyGeometry || fitted.LiteralRecoveryDesignation ||
            !fitted.DesignationFromOcr || fitted.StampDesignationRaw is null ||
            !IsTrustedUpright(fitted.Turn, fitted.Regions.TitleBlock, fitted.Template) ||
            fitted.Regions.TitleBlock is not { } fittedFrame) return null;

        var views = previous.Where(c => c.Page == fitted.Page && !c.Verified && !c.PreviewOnlyGeometry &&
            c.DesignationFromOcr && c.StampDesignationRaw is not null &&
            IsTrustedUpright(c.Turn, c.Regions.TitleBlock, c.Template) &&
            c.Regions.TitleBlock is { } frame && TitleLocator.SameFrame(fittedFrame, frame)).Take(3).ToArray();
        if (views is not [var a, var b] || a.Regions.TitleBlock != b.Regions.TitleBlock ||
            ReferenceEquals(a.Template, b.Template) ||
            (a.DesignationConfidence is not (>= .80 and <= 1)) ||
            (b.DesignationConfidence is not (>= .80 and <= 1))) return null;

        var x = a.Regions.Designation;
        var y = b.Regions.Designation;
        var fittedCell = fitted.Regions.Designation;
        // The two paid direct renders use distinct apertures of the same role,
        // not an identical crop/score duplicated between template hypotheses.
        if (!x.IsValid || !y.IsValid || !fittedCell.IsValid || x.X != y.X || x.Y != y.Y || x.Height != y.Height ||
            Math.Abs(x.Width - y.Width) < Math.Max(x.Width, y.Width) * .06 ||
            !SameField(x, fittedCell) || !SameField(y, fittedCell)) return null;

        var raw = a.StampDesignationRaw!.Trim();
        if (raw.Length is < 6 or > 160 || !raw.Any(char.IsAsciiDigit) ||
            raw.Any(c => char.IsControl(c) || c == '\uFFFD') ||
            !string.Equals(raw, b.StampDesignationRaw!.Trim(), StringComparison.Ordinal) ||
            string.Equals(raw, fitted.StampDesignationRaw.Trim(), StringComparison.Ordinal) ||
            !string.Equals(a.Designation, b.Designation, StringComparison.Ordinal) ||
            string.Equals(a.Designation, fitted.Designation, StringComparison.Ordinal)) return null;

        // Only carry an already-selected display reading; do not infer missing
        // punctuation, transliterate or repair a glyph on this path.
        return ReferenceEquals(a.Template, fitted.Template) ? a :
            ReferenceEquals(b.Template, fitted.Template) ? b : null;

        static bool SameField(Area outer, Area cell)
        {
            var width = Math.Max(0, Math.Min(outer.Right, cell.Right) - Math.Max(outer.X, cell.X));
            var height = Math.Max(0, Math.Min(outer.Bottom, cell.Bottom) - Math.Max(outer.Y, cell.Y));
            var smaller = Math.Min(outer.Width * outer.Height, cell.Width * cell.Height);
            var larger = Math.Max(outer.Width * outer.Height, cell.Width * cell.Height);
            return smaller >= .7 * larger && width * height >= .9 * smaller;
        }
    }

    private static bool AllowedPrimary(TitleTemplate? template) =>
        ReferenceEquals(template, TitleTemplate.Defaults[0]) || ReferenceEquals(template, TitleTemplate.Defaults[1]) ||
        ReferenceEquals(template, TitleTemplate.Defaults[4]);

    private static bool AllowedAlternate(TitleTemplate? template) =>
        AllowedPrimary(template) || ReferenceEquals(template, TitleTemplate.Defaults[3]);

    internal OcrReading? Run(Func<CancellationToken, OcrReading?> trial, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (trials >= MaxTrials || spent.ElapsedMilliseconds >= BudgetMs) return null;
        trials++;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(Math.Max(1, BudgetMs - spent.ElapsedMilliseconds)));
        spent.Start();
        try
        {
            using var work = OcrPerformanceProfile.MeasureWork("StampEvidence");
            var result = trial(limit.Token);
            limit.Token.ThrowIfCancellationRequested();
            return result;
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested && limit.IsCancellationRequested) { return null; }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ArgumentException or
            InvalidDataException or UnauthorizedAccessException or DllNotFoundException or EntryPointNotFoundException or
            BadImageFormatException or PlatformNotSupportedException or Microsoft.ML.OnnxRuntime.OnnxRuntimeException)
        {
            token.ThrowIfCancellationRequested();
            log?.Info("OCR.AdaptiveStamp", $"EvidenceUnavailable={ex.GetType().Name}");
            return null;
        }
        finally { spent.Stop(); }
    }

    internal static Area Inset(Area area, double x, double y) => new(area.X + x * area.Width, area.Y + y * area.Height,
        area.Width * (1 - 2 * x), area.Height * (1 - 2 * y));

    internal static OcrReading? AdmitDesignation(string originalRaw, OcrReading first, OcrReading second)
    {
        var raw = first.Raw.Trim();
        var confidence = Math.Min(first.Confidence, second.Confidence);
        if (!double.IsFinite(confidence) || confidence < .74 || raw.Any(c => char.IsControl(c) || c == '\uFFFD') ||
            !string.Equals(raw, second.Raw.Trim(), StringComparison.Ordinal) ||
            !OnlyObservedInsertions(originalRaw.Trim(), raw)) return null;
        return new(raw, confidence, Math.Min(first.Score, second.Score), raw);
    }

    internal static bool OnlyObservedInsertions(string earlier, string longer)
    {
        int added = longer.Length - earlier.Length;
        if (earlier.Length < 6 || longer.Length > 160 || added is < 1 or > 4 ||
            earlier[0] != longer[0] || earlier[^1] != longer[^1]) return false;
        // Order-preserving validation, not construction. A repeated digit can have
        // multiple possible alignments, so don't assume a greedy first match.
        Span<bool> reachable = stackalloc bool[161];
        reachable.Clear();
        reachable[0] = true;
        for (var j = 0; j < longer.Length; j++)
        {
            bool skippable = j > 0 && j + 1 < longer.Length &&
                (longer[j] == '.' && char.IsLetterOrDigit(longer[j - 1]) && char.IsLetterOrDigit(longer[j + 1]) ||
                 char.IsAsciiDigit(longer[j]) && (longer[j - 1] == longer[j] || longer[j + 1] == longer[j]));
            for (var i = earlier.Length; i >= 0; i--)
                reachable[i] = i <= j + 1 && j + 1 - i <= added &&
                    ((skippable && reachable[i]) || (i > 0 && reachable[i - 1] && earlier[i - 1] == longer[j]));
        }
        return reachable[earlier.Length];
    }
}
