namespace DrawingRenamer.Tests;

// Synthetic tensors with manually chosen frame winners. These tests are separate from the
// decoder author's goldens and deliberately use two co-occurring lookalike ambiguities.
public sealed class TokenEvidenceAdversarialTests
{
    [Fact]
    public void SeparatesTwoConfusablePositionsAndDoesNotInventThirdRankRivalEvidence()
    {
        string[] labels = ["", "А", "8", "В", "0", "О", "7"];
        float[] scores =
        [
            .01f, .98f, .00f, .00f, .00f, .01f, .00f, // reliable prefix
            .02f, .01f, .01f, .01f, .35f, .59f, .01f, // О with observed 0 rival
            .01f, .34f, .01f, .01f, .20f, .42f, .01f, // weaker О frame; 0 only third
            .94f, .01f, .01f, .01f, .01f, .01f, .01f, // blank
            .01f, .01f, .32f, .63f, .01f, .01f, .01f, // В with observed 8 rival
            .48f, .01f, .01f, .49f, .00f, .00f, .01f, // В weaker; blank is rival
            .01f, .01f, .00f, .00f, .00f, .00f, .98f  // reliable suffix
        ];
        var emitted = CtcTokenEvidence.Analyze(scores,labels);
        Assert.Equal("АОВ7",string.Concat(emitted.Select(t=>t.Text)));
        Assert.Equal(4,emitted.Length);
        Assert.Equal((1,3),(emitted[1].StartFrame,emitted[1].EndFrame));
        Assert.Equal((4,6),(emitted[2].StartFrame,emitted[2].EndFrame));
        Assert.Equal("А",emitted[1].Weakest.RivalText);
        Assert.Equal("",emitted[2].Weakest.RivalText);
        Assert.Equal("0",emitted[1].ClosestLookalikeRival!.Value.RivalText);
        Assert.Equal(1,emitted[1].ClosestLookalikeRival!.Value.Frame);
        Assert.Equal("8",emitted[2].ClosestLookalikeRival!.Value.RivalText);
        Assert.Equal(4,emitted[2].ClosestLookalikeRival!.Value.Frame);
        Assert.Null(emitted[0].ClosestLookalikeRival);
        Assert.Null(emitted[3].ClosestLookalikeRival);
    }

    [Fact]
    public void AConfusableThatNeverAppearsAsTopTwoDoesNotBackFillFromMaskOrFilename()
    {
        string[] labels = ["","О","0","Т","1"];
        float[] scores =
        [
            .01f,.00f,.00f,.98f,.01f,
            .31f,.52f,.16f,.00f,.01f, // blank stronger than the visually similar digit
            .01f,.00f,.00f,.00f,.99f,
        ];
        var emitted = CtcTokenEvidence.Analyze(scores,labels);
        Assert.Equal("ТО1",string.Concat(emitted.Select(t=>t.Text)));
        Assert.Equal("О",emitted[1].Text);
        Assert.Equal("",emitted[1].RivalText);
        Assert.Null(emitted[1].ClosestLookalikeRival);
    }

    [Fact]
    public void NonIdentityMappingIsBoundedToUprightRasterAndIgnoresTensorPadding()
    {
        // Eight inputs per frame, 1.5 source pixels per input, at an offset; tensor is padded.
        var geometry = new CtcLineProjection(true,100,24,76,64,40,8,19.5,1.5);
        var e = new CtcFrameEvidence(1,1,.6f,2,"0",.39f);
        var token = new CtcToken("О",1,3,e,e,e);
        Assert.Equal(new CtcNominalPixelSpan(31,56),CtcTokenEvidence.Project(token,8,geometry));
        Assert.Null(CtcTokenEvidence.Project(token with { StartFrame=0 },8,geometry)); // left margin
        Assert.Null(CtcTokenEvidence.Project(token with { EndFrame=5 },8,geometry)); // intersects padded/rejected extent
        Assert.Null(CtcTokenEvidence.Project(token with { EndFrame=4 },8,geometry with { ResizedWidth=32 }));
        Assert.Null(CtcTokenEvidence.Project(token,8,geometry with { LineRight=55 }));
        Assert.Null(CtcTokenEvidence.Project(token,8,geometry with { UprightUnsheared=false }));
        Assert.Null(CtcTokenEvidence.Project(token,8,geometry with { SourcePixelsPerInput=double.PositiveInfinity }));
        Assert.Null(CtcTokenEvidence.Project(token,int.MaxValue,geometry with { InputStepPixels=int.MaxValue }));
    }
}
