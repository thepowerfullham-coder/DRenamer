namespace DrawingRenamer;

internal sealed record ScanTitle(FieldRegions Regions, int Turn, double Slope, IReadOnlyList<Area> NameLines,
    TitleTemplate Template, Area? NameWithDescenders)
{
    internal ScanTitle OnOriginalPage(int turn) => new(new(Regions.Designation.Rotate(-turn),
        Regions.Name.IsValid ? Regions.Name.Rotate(-turn) : default, Regions.TitleBlock?.Rotate(-turn)), turn, Slope,
        NameLines.Select(line => line.Rotate(-turn)).ToArray(), Template, NameWithDescenders?.Rotate(-turn));
}

internal sealed class ScanTitleLocator(Raster raster, int turn, int inkLimit = 560)
{
    private readonly int width = (turn & 1) == 0 ? raster.Width : raster.Height;
    private readonly int height = (turn & 1) == 0 ? raster.Height : raster.Width;

    internal static IEnumerable<ScanTitle> Find(Raster raster, double pageWidth, double pageHeight,
        IReadOnlyList<TitleTemplate> templates, Func<int, Raster> renderUpright, CancellationToken token) =>
        FindAtThreshold(raster, pageWidth, pageHeight, templates, renderUpright, token, 560, null);

    // Optional second pass, only after the normal locator missed. The looser threshold
    // affects rule/ink detection, never the source pixels passed to OCR or the UI.
    internal static IEnumerable<ScanTitle> FindFaded(Raster raster, double pageWidth, double pageHeight,
        IReadOnlyList<TitleTemplate> templates, Func<int, Raster> renderUpright, CancellationToken token,
        TimeSpan? remaining = null)
    {
        token.ThrowIfCancellationRequested();
        var cap = TimeSpan.FromSeconds(2);
        var budget = new ProbeBudget(remaining is { } time && time < cap ? time : cap);
        if (budget.Exhausted || raster.Width is < 64 or > 4096 || raster.Height is < 64 or > 4096 ||
            (long)raster.Width * raster.Height > 6_000_000 ||
            !double.IsFinite(pageWidth) || !double.IsFinite(pageHeight) || pageWidth <= 0 || pageHeight <= 0)
            yield break;
        var limit = FadedInkLimit(raster, token);
        if (limit == 0 || budget.Exhausted) yield break;

        var stamps = FindAtThreshold(raster, pageWidth, pageHeight, templates, renderUpright, token, limit, budget)
            .Take(9).ToArray();
        // Don't expose the first match as authoritative if we stopped searching alternatives.
        if (budget.Exhausted || stamps.Length > 8) yield break;
        foreach (var stamp in stamps) yield return stamp;
    }

    private static int FadedInkLimit(Raster raster, CancellationToken token)
    {
        // At most 512 x 512 samples. Require light paper and sparse but measurable
        // midtone ink: do not promote flat backgrounds or dense photograph textures.
        var hist = new int[256];
        int dx = (raster.Width + 511) / 512, dy = (raster.Height + 511) / 512, n = 0;
        for (int y = dy / 2; y < raster.Height; y += dy)
        {
            token.ThrowIfCancellationRequested();
            for (int x = dx / 2; x < raster.Width; x += dx)
            {
                var i = (y * raster.Width + x) * 4;
                hist[(raster.Pixels[i] + raster.Pixels[i + 1] + raster.Pixels[i + 2]) / 3]++;
                n++;
            }
        }
        var paper = 255;
        var bright = hist[paper];
        while (paper > 0 && bright < n / 5) bright += hist[--paper];
        var cutoff = Math.Min(232, paper - 16);
        if (cutoff < 196) return 0;
        var newInk = 0;
        for (int tone = 187; tone <= cutoff; tone++) newInk += hist[tone];
        return newInk >= Math.Max(24, n / 1200) && newInk <= n / 6 ? (cutoff + 1) * 3 : 0;
    }

    private sealed class ProbeBudget(TimeSpan duration)
    {
        private readonly System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        private int pairsLeft = 12000, framesLeft = 64;
        private long fieldPixelsLeft = 8_000_000;
        private bool aborted;
        internal bool Exhausted => aborted || clock.Elapsed >= duration;
        internal bool TryPair() => pairsLeft-- > 0 && !Exhausted || Abort();
        internal bool TryFrame() => framesLeft-- > 0 && !Exhausted || Abort();
        internal bool TryPixels(long cost) => (fieldPixelsLeft -= cost) >= 0 && !Exhausted || Abort();
        internal bool Abort() { aborted = true; return false; }
    }

    private static IEnumerable<ScanTitle> FindAtThreshold(Raster raster, double pageWidth, double pageHeight,
        IReadOnlyList<TitleTemplate> templates, Func<int, Raster> renderUpright, CancellationToken token,
        int limit, ProbeBudget? budget)
    {
        var layouts = templates.Where(t => t.PageTurn is null)
            .Concat([TitleLocator.RightContinuation, TitleLocator.LeftContinuation]).ToLookup(t => t.WidthMm);
        for (var turn = 0; turn < 4; turn++)
        {
            if (budget?.Exhausted == true) yield break;
            var view = new ScanTitleLocator(raster, turn, limit);
            var pixelsPerMm = view.width / ((turn & 1) == 0 ? pageWidth : pageHeight) * 72 / 25.4;
            IEnumerable<ScanTitle> Matches(ScanTitleLocator v) =>
                layouts.SelectMany(g => new[] { 1d, .75, .5 }.SelectMany(scale =>
                    v.Match(g, g.Key * pixelsPerMm * scale, token, budget)))
                    .DistinctBy(s => (s.Regions, s.Turn, s.Slope, s.Template));
            var found = Collect(Matches(view));
            if (budget?.Exhausted == true) yield break;
            if (turn != 0 && found.Count > 0)
            {
                // Fit at the same pixel alignment for a scan and its PDF quarter-turn copies.
                var upright = new ScanTitleLocator(renderUpright(turn), 0, limit);
                var refined = Collect(Matches(upright).Select(s => s.OnOriginalPage(turn)));
                if (budget?.Exhausted == true) yield break;
                if (refined.Count > 0) found = refined;
            }
            foreach (var stamp in found)
            {
                if (TitleTemplate.Defaults.Contains(stamp.Template) && found.Any(other =>
                    !TitleTemplate.Defaults.Contains(other.Template) &&
                    TitleLocator.SameFrame(other.Regions.TitleBlock!.Value, stamp.Regions.TitleBlock!.Value))) continue;
                yield return stamp;
            }
        }

        List<ScanTitle> Collect(IEnumerable<ScanTitle> values)
        {
            if (budget is null) return values.ToList();
            var result = values.Take(9).ToList();
            if (result.Count > 8) budget.Abort();
            return result;
        }
    }

    private IEnumerable<ScanTitle> Match(IEnumerable<TitleTemplate> layouts, double nominalWidth, CancellationToken token,
        ProbeBudget? budget)
    {
        if (budget?.Exhausted == true) yield break;
        if (nominalWidth < 40 || nominalWidth > width * 1.3) yield break;
        // Intersections in two columns give the position and inclination of the top rule.
        var x1 = (int)(width - nominalWidth * .72);
        var x2 = (int)(width - nominalWidth * .27);
        var rightCrossings = Crossings(x2).ToArray();
        foreach (var y1 in Crossings(x1))
        foreach (var y2 in rightCrossings)
        {
            token.ThrowIfCancellationRequested();
            if (budget is not null && !budget.TryPair()) yield break;
            var slope = (y2 - y1) / (double)(x2 - x1);
            if (Math.Abs(slope) > .06) continue;
            var left = EndOfRule(x1, y1, slope, -1);
            if (left >= x1 - nominalWidth * .08) continue;
            var right = EndOfRule(x1, y1, slope, 1);
            var span = right - left;
            if (span < .75 * nominalWidth || span > 1.25 * nominalWidth || right < width * .8) continue;
            var top = y1 + slope * (left - x1);
            foreach (var template in layouts)
            {
                var depth = span * template.HeightMm / template.WidthMm;
                if (budget is not null && span * depth > 2_000_000) continue;
                if (top + depth < height * .8 || top + depth > height * 1.04) continue;
                var grid = new Grid(left, top, span, depth, slope);
                // A cropped scan may lack the bottom border. Require both sides and the internal rules.
                if (!HasRule(grid, 0, .05, 0, .8) || !HasRule(grid, 1, .05, 1, .8) ||
                    !template.HorizontalRules.All(y => HasRule(grid, .77, y, .90, y))) continue;
                if (template == TitleTemplate.ConstructionWorkingDrawing &&
                    !HasRule(grid, template.Title.X, template.Title.Y, 1, template.Title.Y)) continue;
                if (!template.Title.IsValid)
                {
                    var revisionOnRight = template.Designation.X < .1;
                    var revisionStart = revisionOnRight ? 120d / 185 : 0;
                    var revisionEnd = revisionStart + 65d / 185;
                    if (!HasRule(grid, revisionStart, 1d / 3, revisionEnd, 1d / 3) ||
                        !HasRule(grid, revisionStart, 2d / 3, revisionEnd, 2d / 3) ||
                        !HasRule(grid, revisionOnRight ? revisionStart : template.Designation.X, 0,
                            revisionOnRight ? revisionStart : template.Designation.X, 1) ||
                        !HasRule(grid, revisionOnRight ? template.Designation.X : 175d / 185, 0,
                            revisionOnRight ? template.Designation.X : 175d / 185, 1)) continue;
                }

                if (budget is not null)
                {
                    if (!budget.TryFrame()) yield break;
                    // A faded generic table can share the outer dimensions and some form rules.
                    // Additional positively identified cuts through the name cell invalidate this fit.
                    // Faded-only recovery is deliberately limited to full, two-field stamps.
                    if (!template.Title.IsValid || HasInteriorRules(grid, template.Title, budget, token)) continue;
                }
                var designation = FitText(grid, template.Designation, null, out _, token, budget);
                if (!designation.IsValid) continue;
                var lines = new List<Area>();
                Area? nameWithDescenders = null;
                var name = template.Title.IsValid ? FitText(grid, template.Title, lines, out nameWithDescenders, token, budget) : default;
                if (template.Title.IsValid && !name.IsValid) continue;
                var frame = grid.Bounds(width, height).Rotate(-turn);
                yield return new(new(designation, name, frame), turn, slope, lines, template, nameWithDescenders);
            }
        }
    }

    private readonly record struct Grid(double Left, double Top, double Width, double Height, double Slope)
    {
        public PointD Map(double x, double y) => new(Left + x - Slope * y, Top + y + Slope * x);

        public Area Bounds(int w, int h) => Area.Between(
            new(Math.Max(0, Left - Math.Max(0, Slope * Height)) / w, Math.Max(0, Top + Math.Min(0, Slope * Width)) / h),
            new(Math.Min(w, Left + Width - Math.Min(0, Slope * Height) + 1) / w,
                Math.Min(h, Top + Height + Math.Max(0, Slope * Width) + 1) / h));
    }

    private bool HasRule(Grid grid, double x1, double y1, double x2, double y2)
    {
        var hits = 0;
        var dx = x1 == x2 ? 1 : 0;
        var dy = 1 - dx;
        for (var i = 0; i <= 20; i++)
        {
            var p = grid.Map((x1 + (x2 - x1) * i / 20) * grid.Width, (y1 + (y2 - y1) * i / 20) * grid.Height);
            var x = (int)Math.Round(p.X);
            var y = (int)Math.Round(p.Y);
            if (Dark(x, y) || Dark(x - dx, y - dy) || Dark(x + dx, y + dy)) hits++;
        }
        return hits >= 16;
    }

    private bool HasInteriorRules(Grid grid, Area cell, ProbeBudget budget, CancellationToken token)
    {
        // Count separate strokes, not adjacent pixel rows from the same thick rule.
        var steps = Math.Clamp((int)Math.Ceiling(cell.Height * grid.Height), 1, 256);
        var insideRule = false;
        int runs = 0;
        for (int i = 1; i < steps; i++)
        {
            if ((i & 31) == 1)
            {
                token.ThrowIfCancellationRequested();
                if (budget.Exhausted) return true;
            }
            var part = (double)i / steps;
            if (part is < .07 or > .93) continue;
            var y = cell.Y + cell.Height * part;
            var hit = HasRule(grid, cell.X + cell.Width * .05, y, cell.Right - cell.Width * .05, y);
            if (hit && !insideRule && ++runs >= 2) return true;
            insideRule = hit;
        }
        return false;
    }

    private Area FitText(Grid grid, Area field, List<Area>? lines, out Area? extended,
        CancellationToken token, ProbeBudget? budget)
    {
        extended = null;
        var w = (int)Math.Round(field.Width * grid.Width);
        var h = (int)Math.Round(field.Height * grid.Height);
        if (w < 8 || h < 8 || budget is not null && !budget.TryPixels((long)w * h)) return default;
        var origin = grid.Map(field.X * grid.Width, field.Y * grid.Height);
        var columns = new int[w];
        var rows = new int[h];
        var ink = new bool[w * h];
        for (var y = 2; y < h - 2; y++)
        {
            if ((y & 31) == 2 && StopRow()) return default;
            for (var x = 2; x < w - 2; x++)
            {
                if (!Dark((int)Math.Round(origin.X + x - grid.Slope * y),
                    (int)Math.Round(origin.Y + y + grid.Slope * x))) continue;
                columns[x]++;
                rows[y]++;
                ink[y * w + x] = true;
            }
        }
        var minX = Array.FindIndex(columns, count => count >= Math.Max(2, h * .04));
        var maxX = Array.FindLastIndex(columns, count => count >= Math.Max(2, h * .04));
        var minY = Array.FindIndex(rows, IsTextRow);
        var maxY = Array.FindLastIndex(rows, IsTextRow);
        if (minX < 0 || minY < 0 || maxX <= minX || maxY <= minY) return default;
        if (lines is not null)
        {
            for (var first = minY; first <= maxY; first++)
            {
                if ((first & 31) == 0 && StopRow()) return default;
                if (!IsTextRow(rows[first])) continue;
                var last = first;
                while (last < maxY && (IsTextRow(rows[last + 1]) ||
                       last + 2 <= maxY && IsTextRow(rows[last + 2]))) last++;
                if (last - first >= 3)
                {
                    var lineColumns = new int[w];
                    for (var y = first; y <= last; y++)
                    {
                        if ((y & 31) == 0 && StopRow()) return default;
                        for (var x = minX; x <= maxX; x++)
                            if (ink[y * w + x]) lineColumns[x]++;
                    }
                    var from = Array.FindIndex(lineColumns, n => n >= 2);
                    var to = Array.FindLastIndex(lineColumns, n => n >= 2);
                    if (to > from) lines.Add(Box(first, last, from, to));
                }
                first = last;
            }
            // Keep sparse descenders connected to the text, without extending into separate marks below it.
            var bottom = maxY;
            var limit = Math.Min(h - 2, maxY + Math.Max(1, (maxY - minY + 1) / 5));
            while (bottom < limit && HasConnectedInk(bottom, minX, maxX)) bottom++;
            if (bottom > maxY) extended = Box(minY, bottom, minX, maxX);
        }
        return Box(minY, maxY, minX, maxX);

        bool StopRow()
        {
            token.ThrowIfCancellationRequested();
            return budget?.Exhausted == true;
        }

        bool IsTextRow(int ink) => ink >= Math.Max(3, w * .025);
        Area Box(int first, int last, int from, int to)
        {
            var x1 = Math.Max(0, from - 4);
            var x2 = Math.Min(w, to + 5);
            var y1 = Math.Max(1, first - 4);
            var y2 = Math.Min(h - 1, last + 5);
            var cx = origin.X + (x1 + x2 - grid.Slope * (y1 + y2)) / 2;
            var cy = origin.Y + (y1 + y2 + grid.Slope * (x1 + x2)) / 2;
            return new Area((cx - (x2 - x1) / 2d) / width, (cy - (y2 - y1) / 2d) / height,
                (x2 - x1) / (double)width, (y2 - y1) / (double)height).Rotate(-turn);
        }

        bool HasConnectedInk(int y, int from, int to)
        {
            var current = y * w;
            var next = current + w;
            for (var x = Math.Max(1, from); x <= Math.Min(w - 2, to); x++)
                if (ink[next + x] && (ink[current + x - 1] || ink[current + x] || ink[current + x + 1])) return true;
            return false;
        }
    }

    private IEnumerable<int> Crossings(int x)
    {
        for (var y = (int)(height * .4); y < height; y++)
        {
            if (!Across(y)) continue;
            var start = y;
            while (y + 1 < height && Across(y + 1)) y++;
            if (y - start <= 6) yield return (start + y) / 2;
        }
        bool Across(int y) => Dark(x - 2, y) && Dark(x + 2, y);
    }

    private int EndOfRule(int start, int row, double slope, int step)
    {
        var last = start;
        for (var x = start; x >= 0 && x < width && Math.Abs(x - last) <= 3; x += step)
        {
            var y = (int)Math.Round(row + (x - start) * slope);
            if (Dark(x, y) || Dark(x, y - 1) || Dark(x, y + 1) || Dark(x, y - 2) || Dark(x, y + 2)) last = x;
        }
        return last;
    }

    private bool Dark(int x, int y)
    {
        if ((uint)x >= width || (uint)y >= height) return false;
        var index = turn switch
        {
            1 => (raster.Height - 1 - x) * raster.Width + y,
            2 => (height - 1 - y) * width + width - 1 - x,
            3 => x * raster.Width + raster.Width - 1 - y,
            _ => y * width + x
        };
        var p = index * 4;
        return raster.Pixels[p] + raster.Pixels[p + 1] + raster.Pixels[p + 2] < inkLimit;
    }
}
