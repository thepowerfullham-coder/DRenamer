namespace DrawingRenamer;

// Positive evidence for a gridded table fragment, not a stamp-ranking policy.
internal static class CrossFieldDividerEvidence
{
    internal static bool HasPairedDividers(IReadOnlyList<Segment> pageSegments, FieldRegions fields,
        int turn, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if ((uint)turn > 3 || !fields.Designation.IsValid || !fields.Name.IsValid) return false;

        // Both boxes and segments come from the same recognition page. Work in the
        // candidate's upright frame; an original horizontal rule can become a divider.
        var upper = fields.Designation.Rotate(turn);
        var lower = fields.Name.Rotate(turn);
        var sharedLeft = Math.Max(upper.X, lower.X);
        var sharedRight = Math.Min(upper.Right, lower.Right);
        var sharedWidth = sharedRight - sharedLeft;
        var seamTolerance = Math.Min(.0025, Math.Min(upper.Height, lower.Height) * .08);
        if (sharedWidth < .012 || upper.Y >= lower.Y || upper.Bottom >= lower.Bottom ||
            Math.Abs(upper.Bottom - lower.Y) > seamTolerance)
            return false;

        // A genuine dividing rule crosses most of both cells and the common seam.
        // Do not infer this from separated segments, edge rules, or adjacent rows.
        var left = sharedLeft + sharedWidth * .08;
        var right = sharedRight - sharedWidth * .08;
        var top = upper.Y + upper.Height * .12;
        var bottom = lower.Bottom - lower.Height * .12;
        var seam = (upper.Bottom + lower.Y) / 2;
        var minSeparation = Math.Max(.003, sharedWidth * .14);
        var first = double.PositiveInfinity;
        var last = double.NegativeInfinity;
        for (var i = 0; i < pageSegments.Count; i++)
        {
            if ((i & 127) == 0) token.ThrowIfCancellationRequested();
            var segment = pageSegments[i].Rotate(turn);
            var (a, b) = segment.A.Y <= segment.B.Y ? (segment.A, segment.B) : (segment.B, segment.A);
            if (!(a.Y >= 0 && b.Y <= 1 && a.Y <= top && b.Y >= bottom &&
                a.X >= 0 && a.X <= 1 && b.X >= 0 && b.X <= 1 &&
                Math.Abs(a.X - b.X) <= .0025)) continue;

            if (!Inside(XAt(top)) || !Inside(XAt(bottom))) continue;
            var at = XAt(seam);
            first = Math.Min(first, at);
            last = Math.Max(last, at);
            // Multiple dark pixel columns belonging to the same thick line count once.
            if (last - first >= minSeparation) return true;

            bool Inside(double x) => x > left && x < right;
            double XAt(double y) => a.X + (b.X - a.X) * ((y - a.Y) / (b.Y - a.Y));
        }
        token.ThrowIfCancellationRequested();
        return false;
    }
}
