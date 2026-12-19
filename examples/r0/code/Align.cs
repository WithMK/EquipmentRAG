// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Align
{
    public string CheckAlignTimeout(int elapsedMs, bool received)
    {
        // 정렬 응답 지연
        return !received && elapsedMs > 500 ? "E-024" : "";
    }
}
