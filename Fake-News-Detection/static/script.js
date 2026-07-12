document.addEventListener("DOMContentLoaded", function () {

    const form = document.querySelector("form");
    const textarea = document.querySelector("textarea");
    const button = document.querySelector("button");

    form.addEventListener("submit", function (event) {

        const news = textarea.value.trim();

        if (news.length === 0) {
            alert("Please enter a news article.");
            event.preventDefault();
            return;
        }

        button.disabled = true;
        button.innerHTML = "Analyzing...";
    });

});