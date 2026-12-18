using DrawingRenamer;
namespace Quality;
internal static class SelfTest
{
    public static void Run()
    {
        static void Is(bool value) { if(!value) throw new InvalidOperationException("metric fixture"); }
        foreach(var pair in new[]{("О","0"),("В","8"),("З","3"),("Б","6"),("С","C"),("Р","P"),("Н","H"),("И","N"),("I","1"),("1","l")})
            Is(Measures.Score(pair.Item1,pair.Item2) is {Exact:false,CharacterErrors:1});
        Is(Measures.Score("AB 12","AB13") is { CharacterErrors:2, WordErrors:2,ReferenceWords:2 });
        Is(Measures.Score("AB","A") is { CharacterErrors:1 });
        Is(Measures.Score("A","AB") is { CharacterErrors:1 });
        Is(Measures.Score("ABC","") is { CharacterErrors:3, ReferenceCharacters:3 });
        Is(Measures.Score("🔩","X") is { CharacterErrors:1, ReferenceCharacters:1 });
        Is(Measures.Score(null,"X") is null); Is(Measures.Score("","") is {Exact:true,ReferenceWords:0});
        Is(Measures.Rate(1,0) is null && Measures.Percentile([1,2,3,4],.5)==2 && Measures.Percentile([1,2,3,4],.95)==4);
        Is(Measures.IoU(Area.Full,null)==0 && Measures.IoU(null,Area.Full) is null && Measures.IoU(Area.Full,Area.Full)==1);
    }
}