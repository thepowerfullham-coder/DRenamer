namespace DrawingRenamer;

// A single optional, same-raster tie-breaker. The ordinary candidate score/order
// remain the authority for selecting a stamp, not the result of this experiment.
internal sealed class LeanNameReview(DiagnosticLog? log)
{
    internal sealed record DirectView(Area Region, Raster Raster, OcrReading Reading);
    internal sealed record PreparedView(Raster Crop, OcrReading Direct);
    private int inspections;
    private bool reread;

    internal PreparedView? Prepare(Area field, OcrReading original, DirectView? direct, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (inspections >= 3 || direct is null || direct.Region != field ||
            !HasLiteralSuffix(original.Raw, direct.Reading.Raw) ||
            !double.IsFinite(direct.Reading.Confidence) || direct.Reading.Confidence < .50 ||
            !string.Equals(DrawingAnalyzer.NormalizeName(original.Raw),
                DrawingAnalyzer.NormalizeOcrName(original.Text), StringComparison.Ordinal))
            return null;

        inspections++;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(240));
        var t = limit.Token;
        try
        {
            using var work = OcrPerformanceProfile.MeasureWork("LeanNameEvidence");
            if (FindRightCut(direct.Raster, t) is not { } x) return null;
            return new(CropRight(direct.Raster, x, t), direct.Reading with { Tokens = null });
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested && limit.IsCancellationRequested) { return null; }
    }

    internal OcrReading? Review(int page, PreparedView? prepared,
        Func<Raster, CancellationToken, OcrReading> read, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (reread || prepared is null) return null;
        reread = true;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(600));
        var t = limit.Token;
        try
        {
            using var work = OcrPerformanceProfile.MeasureWork("LeanNameReread");
            t.ThrowIfCancellationRequested();
            var second = read(prepared.Crop, t);
            t.ThrowIfCancellationRequested();
            var direct = prepared.Direct;
            if (!string.Equals(second.Raw, direct.Raw, StringComparison.Ordinal) ||
                !double.IsFinite(second.Confidence) || second.Confidence < Math.Max(.74, direct.Confidence))
                return null;
            // Keep the weaker witnessed confidence; agreement is still correlated.
            return direct with { Text = direct.Raw };
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested && limit.IsCancellationRequested) { return null; }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or ArgumentException or
            InvalidDataException or UnauthorizedAccessException or DllNotFoundException or EntryPointNotFoundException or
            PlatformNotSupportedException or Microsoft.ML.OnnxRuntime.OnnxRuntimeException)
        {
            token.ThrowIfCancellationRequested();
            log?.Info("OCR.LeanName", $"Page={page}; EvidenceUnavailable={ex.GetType().Name}");
            return null;
        }
    }

    internal static bool HasLiteralSuffix(string earlier, string later)
    {
        var prefix = earlier.Length - later.Length;
        return earlier.Length <= 160 && later.Length >= 4 && later.Count(char.IsLetter) >= 3 &&
            prefix is >= 2 and <= 5 && char.IsWhiteSpace(earlier[prefix - 1]) &&
            !later.Any(c => char.IsControl(c) || c == '\uFFFD') &&
            earlier.EndsWith(later, StringComparison.Ordinal);
    }

    internal static int? FindRightCut(Raster image, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        int w = image.Width, h = image.Height;
        long pixels = (long)w * h;
        if (w < 80 || h < 20 || pixels > AdaptiveFieldRecovery.MaxPixels || image.Pixels.Length != 4 * pixels)
            return null;

        int left = w / 10, right = w * 84 / 100;
        var body = new int[h];
        var frameRows = new bool[h];
        var columns = new int[w];
        for (var y = 0; y < h; y++)
        {
            if ((y & 31) == 0) token.ThrowIfCancellationRequested();
            int total = 0, central = 0;
            for (var x = 0; x < w; x++)
                if (Dark(x, y)) { total++; if (x >= left && x < right) central++; }
            // These near-continuous strokes are stamp rules, not a row of text.
            if (total >= w * .73) frameRows[y] = true;
            else body[y] = central;
        }
        var bands = new List<(int Top, int Bottom, int Ink)>();
        for (var y = 0; y < h; y++)
        {
            if (body[y] < Math.Max(2, w / 140)) continue;
            if (bands.Count == 0 || y - bands[^1].Bottom > Math.Max(2, h / 20))
                bands.Add((y, y + 1, body[y]));
            else
            {
                var old = bands[^1];
                bands[^1] = (old.Top, y + 1, old.Ink + body[y]);
            }
        }
        if (bands.Count == 0) return null;
        var print = bands.MaxBy(b => b.Ink);
        var height = print.Bottom - print.Top;
        if (height < Math.Max(4, h / 12) || print.Ink < 40 || bands.Any(b =>
            b != print && b.Ink >= print.Ink * .04 && b.Bottom - b.Top >= Math.Max(3, height * .22)))
            return null;

        for (var y = 0; y < h; y++)
        {
            if ((y & 31) == 0) token.ThrowIfCancellationRequested();
            if (frameRows[y]) continue;
            for (var x = w * 77 / 100; x < w; x++)
                if (Dark(x, y)) columns[x]++;
        }

        // Prove the same full-height cut clears all significant source pixels
        // apart from long horizontal frame rules. Never adjust the left or Y sides.
        int first = -1, start = -1, end = -1;
        for (var x = w * 78 / 100; x <= w * 95 / 100; x++)
        {
            if (x < w * 95 / 100 && columns[x] == 0) { if (first < 0) first = x; continue; }
            if (first >= 0)
            {
                if (start < 0 || x - first > end - start) (start, end) = (first, x);
                first = -1;
            }
        }
        if (start < 0 || end - start < Math.Max(4, w / 24)) return null;
        int cut = start + (end - start) / 2;
        int markLeft = w, markRight = 0, ink = 0, aboveBaseline = 0;
        var baselineTop = print.Top + height * .62;
        var baselineBottom = print.Bottom + height * .12;
        // Pixels on the opposite edge will remain, but two correlated reads
        // might both miss a genuine leading digit. Refuse meaningful left ink
        // on this same baseline; only near-continuous edge rules are excluded.
        for (var x = 0; x < w * .16; x++)
        {
            if ((x & 31) == 0) token.ThrowIfCancellationRequested();
            int fromTop = 0, onBaseline = 0;
            for (var y = 0; y < h; y++)
            {
                if (frameRows[y] || !Dark(x, y)) continue;
                fromTop++;
                if (y >= baselineTop && y <= baselineBottom) onBaseline++;
            }
            if (onBaseline >= Math.Max(2, height / 16) &&
                !(x < w * .035 && fromTop >= h * .75))
                return null;
        }
        for (var y = 0; y < h; y++)
        {
            if ((y & 31) == 0) token.ThrowIfCancellationRequested();
            if (frameRows[y]) continue;
            for (var x = cut; x < w; x++)
            {
                if (!Dark(x, y)) continue;
                if (y >= baselineTop && y <= baselineBottom) return null; // possible printed suffix/punctuation
                if (y < baselineTop) aboveBaseline++;
                ink++;
                markLeft = Math.Min(markLeft, x);
                markRight = Math.Max(markRight, x + 1);
            }
        }
        if (ink < 3 || ink > print.Ink * .085 || aboveBaseline < ink * .70 ||
            markLeft < w * .86 || markRight < w * .95 || markRight - markLeft > w * .12)
            return null;
        return cut;

        bool Dark(int x, int y)
        {
            var i = (w * y + x) * 4;
            return image.Pixels[i] + image.Pixels[i + 1] + image.Pixels[i + 2] < 570;
        }
    }

    private static Raster CropRight(Raster source, int right, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var pixels = new byte[4 * right * source.Height];
        for (var y = 0; y < source.Height; y++)
        {
            if ((y & 31) == 0) token.ThrowIfCancellationRequested();
            source.Pixels.AsSpan(4 * source.Width * y, right * 4).CopyTo(pixels.AsSpan(4 * right * y, right * 4));
        }
        return new(right, source.Height, pixels);
    }
}
