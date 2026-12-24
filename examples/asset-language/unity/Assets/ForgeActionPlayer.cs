using UnityEngine;

// Each independently sampled clip has its own model instance to restore its starting pose on selection.
public sealed class ForgeActionPlayer : MonoBehaviour
{
    public GameObject[] models, bindings;
    public AnimationClip[] clips;
    public Camera view;
    public Vector3 viewOffset = new Vector3(9, 4, -8);
    public ForgeRuntimePlayer runtime;
    int selected;
    float time;
    bool paused;

    void Start() => Select(0);

    public void Select(int index)
    {
        if (runtime) runtime.gameObject.SetActive(false);
        selected = index;
        for (int i = 0; i < models.Length; i++) models[i].SetActive(i == index);
        time = 0;
        Sample();
    }

    void Sample()
    {
        clips[selected].SampleAnimation(bindings[selected], time);
        var renderers = models[selected].GetComponentsInChildren<Renderer>();
        if (renderers.Length == 0 || !view) return;
        Bounds bounds = renderers[0].bounds;
        foreach (Renderer renderer in renderers) bounds.Encapsulate(renderer.bounds);
        view.transform.position = bounds.center + viewOffset;
        view.transform.LookAt(bounds.center);
        view.orthographicSize = Mathf.Max(1, bounds.extents.magnitude);
    }

    void Update()
    {
        if (runtime && runtime.gameObject.activeSelf) return;
        if (!paused)
        {
            time = Mathf.Min(time + Time.deltaTime, clips[selected].length);
            Sample();
        }
    }

    void OnGUI()
    {
        GUILayout.BeginArea(new Rect(16, 16, 320, Screen.height - 32));
        foreach (var clip in clips)
        {
            int index = System.Array.IndexOf(clips, clip);
            if (GUILayout.Button(clip.name)) Select(index);
        }
        if (runtime && GUILayout.Button("Play authored sequence"))
        {
            foreach (var model in models) model.SetActive(false);
            runtime.gameObject.SetActive(true);
            runtime.ResetSequence();
        }
        if (runtime && runtime.gameObject.activeSelf)
        {
            if (GUILayout.Button(runtime.Playing ? "Pause sequence" : "Resume sequence")) runtime.Playing = !runtime.Playing;
            GUILayout.EndArea();
            return;
        }
        if (GUILayout.Button(paused ? "Play" : "Pause")) paused = !paused;
        if (GUILayout.Button("Restart")) Select(selected);
        float next = GUILayout.HorizontalSlider(time, 0, clips[selected].length);
        if (next != time) { time = next; Sample(); }
        GUILayout.EndArea();
    }
}
