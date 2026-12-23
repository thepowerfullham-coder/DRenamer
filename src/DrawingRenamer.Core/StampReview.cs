namespace DrawingRenamer;

internal enum StampGeometry { Unknown, Grid, Fitted }
internal readonly record struct StampFieldHint(int Page, bool IsDesignation, string Text);
internal sealed record FittedPairAlternative(int Page, int Turn, string Incumbent, string Designation, string Name);

// Suggestions never select a region, steer a turn, or remove competing readings.
internal static class StampReview
{
    // Existing strong-read and weak-read limits; confidence alone cannot validate a field.
    private const double Strong = .92, Weak = .65, Admission = .35;

    internal static Candidate? Suggest(IReadOnlyList<Candidate> candidates, IReadOnlyList<(int Page, int Turn)> layouts)
    {
        if (candidates.Count < 2) return null;
        var masks = layouts.GroupBy(s => s.Page).ToDictionary(g => g.Key, g => g.Aggregate(0, (m, s) => m | 1 << s.Turn));
        Candidate? winner = null;
        foreach (var c in candidates)
        {
            if (!KnownGrid(c) || c.OcrDesignationReading is not { } d || c.NameOcrConfidence is not { } n) return null;
            var here = 1 << c.Turn;
            var mask = masks.GetValueOrDefault(c.Page);
            if (mask == here && d.Confidence >= Strong && n >= Strong && DrawingAnalyzer.LooksLikeGuessedPair(c) &&
                c.NameWithoutDocumentType is { Length: > 0 } && RenameService.FileName(c.Designation, c.Name) is not null)
            {
                if (winner is not null) return null;
                winner = c;
            }
            // A short code can be real. It may yield only when the GRID itself also has conflicting orientations;
            // two plausible stamps, a text-layer field, or a separately fitted rival always require manual choice.
            else if ((mask & here) == 0 || (mask & ~here) == 0 || c.StampGeometry == StampGeometry.Fitted ||
                !(d.Confidence is >= 0 and < Weak && n is >= 0 and < Strong) || DrawingAnalyzer.LooksLikeGuessedPair(c))
                return null;
        }
        return winner is not null && candidates.Count(c => c.Page == winner.Page) == 1 ? winner : null;
    }

    private static bool KnownGrid(Candidate c) => c.StampGeometry != StampGeometry.Unknown && !c.Verified &&
        c.Page > 0 && c.Turn is >= 0 and <= 3 &&
        c.OcrConfidence is not null && c.Template is { Title.IsValid: true, PageTurn: null } template &&
        TitleTemplate.Defaults.Contains(template) && c.Regions is { Designation.IsValid: true, Name.IsValid: true,
            TitleBlock: { IsValid: true } frame } && Inside(frame, c.Regions.Designation) && Inside(frame, c.Regions.Name);

    private static bool Inside(Area outer, Area inner) =>
        outer.Contains(new(inner.X, inner.Y)) && outer.Contains(new(inner.Right, inner.Bottom));

    // Refits can borrow a name, punctuation or a field rectangle from a different reading.
    internal static bool GenuineFittedPair(Candidate raw, Candidate choice) =>
        raw.StampGeometry == StampGeometry.Fitted && raw.OcrDesignationReading is not null && raw.NameOcrConfidence is not null &&
        raw.Designation == choice.Designation && raw.Name == choice.Name && raw.Page == choice.Page && raw.Turn == choice.Turn &&
        raw.Regions == choice.Regions;

    // The pair is an already accepted reading from a different ink crop, not a reconstruction or a vote.
    internal static FittedPairAlternative? OtherFittedPair(Candidate primary, IReadOnlyList<Candidate> accepted,
        IReadOnlySet<Candidate> genuine)
    {
        if (!genuine.Contains(primary) || !KnownGrid(primary) || primary.StampGeometry != StampGeometry.Fitted ||
            primary.OcrDesignationReading is null || primary.Regions.TitleBlock is not { } frame) return null;
        var nominal = Nominal(primary);
        var firstInk = primary.Regions.Designation;
        if (!Inside(nominal, firstInk)) return null;

        Candidate? alternative = null;
        foreach (var c in accepted)
        {
            if (!genuine.Contains(c) || !KnownGrid(c) || c.StampGeometry != StampGeometry.Fitted ||
                c.Page != primary.Page || c.Turn != primary.Turn || c.Regions.TitleBlock != frame ||
                c.Name != primary.Name || c.Regions.Name != primary.Regions.Name || c.OcrDesignationReading is null)
                return null;
            if (c.Designation == primary.Designation) continue;
            var ink = c.Regions.Designation;
            var otherNominal = Nominal(c);
            if (ink == firstInk || !Inside(nominal, ink) || !Inside(otherNominal, ink) || !Inside(otherNominal, firstInk) ||
                !ink.Contains(Center(firstInk)) || !firstInk.Contains(Center(ink)) ||
                c.Designation.Length == 0 || !c.Designation.Any(char.IsLetterOrDigit) ||
                (alternative is not null && alternative.Designation != c.Designation))
                return null;
            alternative ??= c;
        }
        return alternative is null ? null : new(alternative.Page, alternative.Turn, primary.Designation,
            alternative.Designation, alternative.Name);

        Area Nominal(Candidate c) => c.Template!.Designation.Inside(frame.Rotate(c.Turn)).Rotate(-c.Turn);
        static PointD Center(Area a) => new(a.X + a.Width / 2, a.Y + a.Height / 2);
    }

    internal static StampFieldHint? PartialField(Candidate c)
    {
        if (!KnownGrid(c) || c.OcrDesignationReading is not { } d || c.NameOcrConfidence is not { } n) return null;
        if (d.Confidence >= Strong && n < Admission && c.Name.Length == 0 && c.Designation.Any(char.IsLetterOrDigit) &&
            RenameService.FileName(c.Designation, "") is not null)
            return new(c.Page, true, c.Designation);
        if (n >= Strong && d.Confidence < Admission && c.Designation.Length == 0 &&
            c.NameWithoutDocumentType is { Length: > 0 } name && name.Any(char.IsLetter) &&
            RenameService.FileName("A", c.Name) is not null)
            return new(c.Page, false, c.Name);
        return null;
    }

    internal static StampFieldHint? AgreedField(IReadOnlyList<Candidate> direct, IReadOnlyList<Candidate> fitted,
        IReadOnlyList<(int Page, int Turn)> layouts, IReadOnlyList<LocatedTitle> located)
    {
        if (direct.Count == 0 || fitted.Count == 0 || PartialField(direct[0]) is not { } hint) return null;
        var first = direct[0];
        if (!layouts.Contains((first.Page, first.Turn)) || layouts.Any(s => s != (first.Page, first.Turn)) ||
            located.Count == 0 || located.Any(l => !l.Verified || l.Turn != first.Turn || l.Template != first.Template ||
                l.PageFrame != first.Regions.TitleBlock)) return null;
        var cell = hint.IsDesignation ? first.Regions.Designation : first.Regions.Name;
        bool Agrees(Candidate c) => c.Page == first.Page && c.Turn == first.Turn && c.Template == first.Template &&
            c.Regions.TitleBlock is { } frame && TitleLocator.SameFrame(frame, first.Regions.TitleBlock!.Value) &&
            PartialField(c) == hint;
        if (!direct.All(c => c.StampGeometry == StampGeometry.Grid && Agrees(c))) return null;
        foreach (var c in fitted)
        {
            var ink = hint.IsDesignation ? c.Regions.Designation : c.Regions.Name;
            // A separate ink-fitted crop must stay inside the original cell; the same read is not a second vote.
            if (c.StampGeometry != StampGeometry.Fitted || !Agrees(c) || ink == cell ||
                !Inside(cell, ink)) return null;
        }
        return hint;
    }
}
