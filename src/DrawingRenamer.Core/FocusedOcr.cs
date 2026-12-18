namespace DrawingRenamer;

internal readonly record struct OcrLineReading(string Text, double Confidence, CtcToken[]? Tokens = null,
    int Frames = 0, CtcLineProjection Projection = default, int Top = 0, int Bottom = 0);

internal sealed record OcrFocusSource(Raster Raster, OcrLineReading Line);

internal sealed record OcrTokenEvidence(int Count, int Weak, double? MinimumMargin, bool Incomplete,
    OcrFocusSource? Source = null)
{
    internal bool Uncertain => Incomplete || Weak > 0;
    internal static OcrTokenEvidence Unavailable { get; } = new(0, 0, null, true);

    internal static OcrTokenEvidence Collect(IReadOnlyList<OcrLineReading> lines, Raster? uprightFocusSource = null)
    {
        int count = 0, weak = 0;
        double? minMargin = null;
        bool incomplete = lines.Count == 0;
        foreach (var line in lines)
        {
            if (line.Tokens is not { Length: > 0 } observed) { incomplete = true; continue; }
            foreach (var item in observed)
            {
                if (string.IsNullOrWhiteSpace(item.Text)) continue;
                count++;
                if (IsWeak(item)) weak++;
                minMargin = minMargin is { } current ? Math.Min(current, item.MinimumMargin) : item.MinimumMargin;
            }
        }
        var focus = uprightFocusSource is not null && lines.Count == 1 && !incomplete && weak == 1
            ? new OcrFocusSource(uprightFocusSource, lines[0]) : null;
        return new(count, weak, minMargin, incomplete || count == 0, focus);
    }

    internal static OcrTokenEvidence Combine(IEnumerable<OcrReading> reading)
    {
        int count = 0, weak = 0;
        double? minMargin = null;
        bool incomplete = false;
        foreach (var item in reading)
        {
            var evidence = item.Tokens ?? Unavailable;
            count += evidence.Count;
            weak += evidence.Weak;
            incomplete |= evidence.Incomplete;
            if (evidence.MinimumMargin is { } margin)
                minMargin = minMargin is { } current ? Math.Min(current, margin) : margin;
        }
        // A composed name has no single line/crop coordinate system.
        return new(count, weak, minMargin, incomplete || count == 0);
    }

    // Heuristics over uncalibrated model scores, not statements about correctness.
    // The blank class often wins at a run boundary. A narrow margin against another
    // character or a close lookalike is distinct from that boundary effect.
    internal static bool IsWeak(CtcToken token) =>
        token.WinnerScore < .62f || token.Margin < .14f ||
        token.Weakest.RivalIndex != 0 && token.MinimumMargin < .18f ||
        token.ClosestLookalikeRival is { Margin: < .24f };

    internal static bool IsStrong(CtcToken token) =>
        !IsWeak(token) && token.WinnerScore >= .75f && token.Margin >= .35f;
}

internal enum FocusDecision { NoGrounding, Skipped, Unconfirmed, SameObservation, Conflict }
internal sealed record OcrFocusRequest(Raster Crop, string LeftAnchor, string Middle, string RightAnchor,
    string Rival, int X, int Y);

internal static class FocusedOcr
{
    // A conservative subline comparison, not a crop-to-glyph or PDF page coordinate map.
    internal static OcrFocusRequest? TryCreate(OcrFocusSource source, string raw, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var image = source.Raster;
        var line = source.Line;
        var projection = line.Projection;
        if (image.Width < 12 || image.Height < 8 || (long)image.Width * image.Height > AdaptiveFieldRecovery.MaxPixels ||
            image.Pixels.Length != 4L * image.Width * image.Height || projection.RasterWidth != image.Width ||
            projection.LineLeft < 1 || projection.LineRight >= image.Width ||
            line.Top < 1 || line.Bottom >= image.Height || line.Bottom - line.Top < 6 ||
            line.Tokens is not { Length: >= 5 and <= 160 } items || !string.Equals(raw, line.Text, StringComparison.Ordinal) ||
            !string.Equals(raw, string.Concat(items.Select(t => t.Text)), StringComparison.Ordinal) ||
            items.Any(t => t.Text.Length != 1 || !(char.IsLetterOrDigit(t.Text[0]) || ".-/_".Contains(t.Text[0]))))
            return null;

        var weak = -1;
        for (var i = 0; i < items.Length; i++)
        {
            if (!OcrTokenEvidence.IsWeak(items[i])) continue;
            if (weak >= 0) return null;
            weak = i;
        }
        if (weak < 2 || weak + 2 >= items.Length || !char.IsLetterOrDigit(items[weak].Text[0]) ||
            items[weak].ClosestLookalikeRival is not { Margin: < .24f } rival ||
            !Anchor(items[weak - 1]) || !Anchor(items[weak + 1])) return null;

        var leftAnchor = items[weak - 1].Text;
        var rightAnchor = items[weak + 1].Text;
        // Exact surrounding observations must identify one occurrence. Repeated
        // anchors such as "1?1" in "111111" do not locate the uncertain token.
        var matches = 0;
        for (var i = 1; i + 1 < items.Length; i++)
            if (items[i - 1].Text == leftAnchor && items[i + 1].Text == rightAnchor) matches++;
        if (matches != 1) return null;

        var spans = new CtcNominalPixelSpan[5];
        for (var i = 0; i < spans.Length; i++)
        {
            var span = CtcTokenEvidence.Project(items[weak - 2 + i], line.Frames, projection);
            if (span is not { } valid || i > 0 && spans[i - 1].Right > valid.Left) return null;
            spans[i] = valid;
        }

        // Two independently measured white columns bound the requested subline.
        // Interval projection merely tells us where to look for these gaps in the
        // exact upright raster provided to the model; it cannot establish a glyph.
        var height = line.Bottom - line.Top;
        var margin = Math.Max(1, height / 6);
        var y0 = line.Top - margin;
        var y1 = line.Bottom + margin;
        if (y0 < 0 || y1 > image.Height) return null;
        var left = Gap(spans[0], spans[1]);
        var right = Gap(spans[3], spans[4]);
        if (left is not { } x0 || right is not { } x1 || x1 - x0 < 5
            || x1 - x0 > (projection.LineRight - projection.LineLeft) * .75) return null;
        // Each nominal interior support must still have visible pixels and be
        // inside the physical cut. Never allow a cut through an anchor interval.
        for (var k = 1; k < 4; k++)
            if (spans[k].Left <= x0 || spans[k].Right >= x1 || !HasInk(spans[k])) return null;

        var w = x1 - x0;
        var h = y1 - y0;
        if ((long)w * h > 180_000) return null;
        token.ThrowIfCancellationRequested();
        var pixels = new byte[4 * w * h];
        for (var y = 0; y < h; y++)
        {
            if ((y & 31) == 0) token.ThrowIfCancellationRequested();
            image.Pixels.AsSpan((image.Width * (y0 + y) + x0) * 4, w * 4).CopyTo(pixels.AsSpan(y * w * 4, w * 4));
        }
        return new(new(w, h, pixels), leftAnchor, items[weak].Text, rightAnchor, rival.RivalText, x0, y0);

        static bool Anchor(CtcToken item) => OcrTokenEvidence.IsStrong(item) && char.IsLetterOrDigit(item.Text[0]);
        bool Dark(int x, int y)
        {
            var i = (y * image.Width + x) * 4;
            return image.Pixels[i] + image.Pixels[i + 1] + image.Pixels[i + 2] < 685;
        }
        bool HasInk(CtcNominalPixelSpan range)
        {
            int ink = 0;
            for (var y = line.Top; y < line.Bottom; y++)
            {
                if ((y & 31) == 0) token.ThrowIfCancellationRequested();
                for (var x = range.Left; x < range.Right; x++)
                    if (Dark(x, y) && ++ink >= 2) return true;
            }
            return false;
        }
        int? Gap(CtcNominalPixelSpan a, CtcNominalPixelSpan b)
        {
            // Search only the small gap between nominal runs, not neighbouring cells
            // or arbitrarily distant white space.
            const int maximumSearchWidth = 48;
            int width = b.Left - a.Right;
            if (width < 2 || width > maximumSearchWidth) return null;
            int first = -1, start = -1, end = -1;
            for (var x = a.Right; x <= b.Left; x++)
            {
                token.ThrowIfCancellationRequested();
                bool white = x < b.Left;
                for (var y = y0; white && y < y1; y++)
                {
                    if ((y & 31) == 0) token.ThrowIfCancellationRequested();
                    white = !Dark(x, y);
                }
                if (white) { if (first < 0) first = x; continue; }
                if (first >= 0)
                {
                    if (x - first >= 2)
                    {
                        if (start >= 0) return null; // competing independent gaps
                        (start, end) = (first, x);
                    }
                    first = -1;
                }
            }
            return start < 0 ? null : start + (end - start) / 2;
        }
    }

    internal static FocusDecision Compare(OcrFocusRequest request, OcrReading reading)
    {
        if (reading.Tokens is not { Incomplete: false, Weak: 0, Count: 3 } ||
            reading.Tokens.MinimumMargin is not >= .35 ||
            reading.Raw.Length != 3 || !char.IsLetterOrDigit(reading.Raw[1]) ||
            !reading.Raw.StartsWith(request.LeftAnchor, StringComparison.Ordinal) ||
            !reading.Raw.EndsWith(request.RightAnchor, StringComparison.Ordinal))
            return FocusDecision.Unconfirmed;
        var observed = reading.Raw[1].ToString();
        return observed == request.Middle ? FocusDecision.SameObservation
            : observed == request.Rival ? FocusDecision.Conflict : FocusDecision.Unconfirmed;
    }
}
