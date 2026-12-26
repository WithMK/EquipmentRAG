// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Reader
{
    public string CheckBarcode(int elapsedMs, bool received)
    {
        // 바코드 해독 지연
        return !received && elapsedMs > 310 ? "E-402" : "";
    }
}
