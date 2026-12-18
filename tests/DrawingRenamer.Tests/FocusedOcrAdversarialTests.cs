namespace DrawingRenamer.Tests;

public sealed class FocusedOcrAdversarialTests
{
    [Fact]
    public void FocusedRequestUsesOnlyBoundedPixelsOfTheOriginalUprightRaster()
    {
        var source = Field("Д7О2Б",(2,"0"));
        var immutable = source.Raster.Pixels.ToArray();
        var request = Assert.IsType<OcrFocusRequest>(FocusedOcr.TryCreate(source,source.Line.Text,default));

        Assert.Equal(("7","О","2"),(request.LeftAnchor,request.Middle,request.RightAnchor));
        // Independent source intervals: the outer cuts bisect [16,24) and [52,60).
        Assert.Equal((20,6,36,20),(request.X,request.Y,request.Crop.Width,request.Crop.Height));
        for (int y=0;y<request.Crop.Height;y++)
        {
            var expected = immutable.AsSpan(4*((request.Y+y)*source.Raster.Width+request.X),4*request.Crop.Width);
            var actual = request.Crop.Pixels.AsSpan(4*y*request.Crop.Width,4*request.Crop.Width);
            Assert.True(expected.SequenceEqual(actual));
        }
        Assert.Equal(immutable,source.Raster.Pixels);
    }

    [Fact]
    public void NearTiesAtTwoSimilarPositionsCannotBePromotedToAOneCharacterDecision()
    {
        var source = Field("ДВО2Б",(1,"8"),(2,"0"));
        var evidence = OcrTokenEvidence.Collect([source.Line],source.Raster);
        Assert.True(evidence.Uncertain);
        Assert.Equal(2,evidence.Weak);
        Assert.Null(evidence.Source);
        Assert.Null(FocusedOcr.TryCreate(source,source.Line.Text,default));
        var multipleLines = OcrTokenEvidence.Collect([source.Line,Field("ДМ42Б").Line],source.Raster);
        Assert.Null(multipleLines.Source);
    }

    [Fact]
    public void RefusesWrongRawAmbiguousAnchorsAndNonGroundedCoordinates()
    {
        var source = Field("Д7О2Б",(2,"0"));
        Assert.Null(FocusedOcr.TryCreate(source,"Д702Б",default)); // same masked display would not be evidence
        var repeated = Field("Б7О2Д7А2Г",(2,"0"));
        Assert.Null(FocusedOcr.TryCreate(repeated,repeated.Line.Text,default));
        Assert.Null(FocusedOcr.TryCreate(source with
        {
            Line=source.Line with { Projection=source.Line.Projection with { UprightUnsheared=false } }
        },source.Line.Text,default));
        Assert.Null(FocusedOcr.TryCreate(source with
        {
            Line=source.Line with { Projection=source.Line.Projection with { LineRight=source.Raster.Width } }
        },source.Line.Text,default));
        Assert.Throws<OperationCanceledException>(()=>
            FocusedOcr.TryCreate(source,source.Line.Text,new CancellationToken(canceled:true)));
    }

    [Fact]
    public void NominalBoxesCannotReplaceTheActualInkAndWhiteGapsInTheField()
    {
        var noInk = Field("Д7О2Б",(2,"0"));
        Paint(noInk.Raster,36,8,40,24,255); // remove all observed middle ink without changing CTC metadata
        Assert.Null(FocusedOcr.TryCreate(noInk,noInk.Line.Text,default));

        var ruled = Field("Д7О2Б",(2,"0"));
        Paint(ruled.Raster,16,15,24,16,0); // continuous line eliminates left gap
        Assert.Null(FocusedOcr.TryCreate(ruled,ruled.Line.Text,default));

        var twoGaps = Field("Д7О2Б",(2,"0"));
        Paint(twoGaps.Raster,20,11,21,21,0); // two competing plausible white gaps
        Assert.Null(FocusedOcr.TryCreate(twoGaps,twoGaps.Line.Text,default));

        var accent = Field("Д7О2Б",(2,"0"));
        Paint(accent.Raster,16,6,24,7,0); // ink outside line.Top, but inside the copied margin
        Assert.Null(FocusedOcr.TryCreate(accent,accent.Line.Text,default));
    }

    [Fact]
    public void EqualRawIsOnlySameObservationDisagreeingRawIsOnlyConflict()
    {
        var source = Field("Д7О2Б",(2,"0"));
        var request = Assert.IsType<OcrFocusRequest>(FocusedOcr.TryCreate(source,source.Line.Text,default));
        var baseline = new OcrReading("Д702Б",.91,.91,"Д7О2Б",OcrTokenEvidence.Collect([source.Line],source.Raster));
        OcrReading Read(string raw,int weak=0,bool incomplete=false,double? margin=.80) =>
            new("702",.99,.99,raw,new OcrTokenEvidence(raw.Length,weak,margin,incomplete));
        Assert.Equal(FocusDecision.SameObservation,FocusedOcr.Compare(request,Read("7О2")));
        Assert.Equal(FocusDecision.Conflict,FocusedOcr.Compare(request,Read("702"))); // equal display, differing raw
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7В2"))); // unrelated after the cut
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("1О2"))); // unstable left anchor
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7О3"))); // unstable right anchor
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7О2",weak:1)));
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7О2",incomplete:true)));
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7О2",margin:.17)));
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7?2")));
        Assert.Equal(FocusDecision.Unconfirmed,FocusedOcr.Compare(request,Read("7О2") with { Tokens=null }));
        Assert.Equal("Д7О2Б",baseline.Raw);
        Assert.Equal(.91,baseline.Confidence);
        Assert.True(baseline.Tokens!.Uncertain);
    }

    private static OcrFocusSource Field(string raw,params (int At,string Rival)[] weak)
    {
        var raster = new Raster(160,32,Enumerable.Repeat((byte)255,4*160*32).ToArray());
        var tokens = new CtcToken[raw.Length];
        for (int i=0;i<raw.Length;i++)
        {
            int frame=1+3*i,x=8+4*frame;
            var rival=weak.Where(w=>w.At==i).Select(w=>w.Rival).SingleOrDefault();
            var e=rival is null ? new CtcFrameEvidence(frame,i+1,.98f,0,"",.01f)
                : new CtcFrameEvidence(frame,i+1,.54f,30,rival,.44f);
            tokens[i]=new(raw[i].ToString(),frame,frame+1,e,e,rival is null ? null : e);
            Paint(raster,x+1,12,x+3,19,0);
        }
        var projection=new CtcLineProjection(true,160,9,152,288,288,8,8,.5);
        return new(raster,new OcrLineReading(raw,.91,tokens,36,projection,8,24));
    }

    private static void Paint(Raster raster,int left,int top,int right,int bottom,byte value)
    {
        for(int y=top;y<bottom;y++)
        for(int x=left;x<right;x++)
        {
            var i=4*(y*raster.Width+x);
            raster.Pixels[i]=raster.Pixels[i+1]=raster.Pixels[i+2]=value;
        }
    }
}
