// The ribbon picks what the page shows: one game at a time, or the studio section alone.
// Without JavaScript every section is visible and the ribbon links jump between them.
{
  const links = [...document.querySelectorAll('.ribbon nav a')];
  const games = [...document.querySelectorAll('.game')];
  const defaultPage = games[0].id;

  const show = () => {
    const wanted = location.hash.slice(1);
    const page = links.some(a => a.hash === `#${wanted}`) ? wanted : defaultPage;

    for (const game of games) game.hidden = game.id !== page;
    for (const a of links) {
      if (a.hash === `#${page}`) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    }
    const label = links.find(a => a.hash === `#${page}`).textContent;
    document.title = `${label} | Chalant Garaf Studios`;
    window.scrollTo(0, 0);
  };

  addEventListener('hashchange', show);
  show();
}
