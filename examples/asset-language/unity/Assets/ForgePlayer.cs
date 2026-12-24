using UnityEngine;

// Scrub and replay the imported clips directly, including the translated body track.
public sealed class ForgePlayer : MonoBehaviour
{
    public static readonly string[] Titles = {
        "Original", "Red cape", "Mace", "Slower walk", "Walk and jump", "Spiked helmet"
    };

    public GameObject[] models = new GameObject[6];
    public GameObject[] bindings = new GameObject[6];
    public AnimationClip[] clips = new AnimationClip[6];
    public Camera view;
    public int revision;
    float time;
    float speed = 1f;
    float azimuth = 30f;
    bool paused;

    void Start() => Select(revision);

    public void Select(int index)
    {
        revision = (index + models.Length) % models.Length;
        for (int i = 0; i < models.Length; i++) models[i].SetActive(i == revision);
        Seek(0);
    }

    public void Seek(float seconds)
    {
        var clip = clips[revision];
        time = Mathf.Clamp(seconds, 0, clip.length - .0001f);
        clip.SampleAnimation(bindings[revision], time);
    }

    public void Orbit(float degrees)
    {
        azimuth = degrees;
        var target = new Vector3(0, 1.03f, .45f);
        view.transform.position = target + Quaternion.Euler(0, degrees, 0) * new Vector3(0, 1.3f, 5f);
        view.transform.LookAt(target);
    }

    void Update()
    {
        if (!paused) Seek((time + Time.deltaTime * speed) % clips[revision].length);
        view.orthographicSize = Mathf.Max(1.55f, 1.38f / view.aspect);
    }

    void OnGUI()
    {
        var e = Event.current;
        if (e.type == EventType.KeyDown)
        {
            if (e.keyCode == KeyCode.LeftArrow) Select(revision - 1);
            if (e.keyCode == KeyCode.RightArrow) Select(revision + 1);
            if (e.keyCode == KeyCode.Space) paused = !paused;
        }
        float width = Mathf.Min(Screen.width - 24, 580);
        GUILayout.BeginArea(new Rect((Screen.width - width) / 2, Screen.height - 105, width, 96), GUI.skin.box);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Previous")) Select(revision - 1);
        GUILayout.FlexibleSpace();
        GUILayout.Label($"{revision + 1} / {models.Length}     {Titles[revision]}");
        GUILayout.FlexibleSpace();
        if (GUILayout.Button("Next")) Select(revision + 1);
        GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();
        if (GUILayout.Button(paused ? "Play" : "Pause", GUILayout.Width(54))) paused = !paused;
        float duration = clips[revision].length;
        float cursor = GUILayout.HorizontalSlider(time, 0, duration, GUILayout.ExpandWidth(true));
        if (!Mathf.Approximately(time, cursor)) Seek(cursor);
        GUILayout.Label($"{time:F2} / {duration:F2} s", GUILayout.Width(98));
        GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();
        GUILayout.Label("View");
        Orbit(GUILayout.HorizontalSlider(azimuth, -180, 180, GUILayout.ExpandWidth(true)));
        if (GUILayout.Button("Front")) Orbit(30);
        if (GUILayout.Button("Back")) Orbit(160);
        if (GUILayout.Button($"Speed  {speed:0.##}x")) speed = speed == 1f ? .5f : speed == .5f ? .25f : 1f;
        GUILayout.EndHorizontal();
        GUILayout.EndArea();
    }
}
