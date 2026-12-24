mergeInto(LibraryManager.library, {
    ForgeNotify: function (ptr) {
        if (window.forgeNotify) window.forgeNotify(JSON.parse(UTF8ToString(ptr)));
    }
});
